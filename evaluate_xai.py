"""
Runs the full XAI evaluation: for the SAME fixed test subset, SAME target
layer, SAME predicted class per image -- generate explanations from all three
methods and compute every metric (faithfulness, localization, stability),
plus the model-randomization sanity check on a small diagnostic subset.

Usage:
    python evaluate_xai.py --checkpoint checkpoints/resnet18_pet.pt --n-samples 300
"""

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import get_xai_eval_dataset, get_fixed_xai_subset_indices, IMAGENET_MEAN, IMAGENET_STD
from resnet import build_model, get_target_layer
from cam_methods import METHODS
from faithfulness import insertion_curve, deletion_curve, confidence_drop
from localization import localization_metrics
from robustness import stability_check, cascading_randomization_check

# A heatmap whose max value is at or below this is treated as degenerate
# (effectively all-zero after ReLU + normalize -- e.g. Score-CAM when no
# channel-mask increases the target-class confidence above baseline). Such a
# heatmap has an undefined/arbitrary argmax (Pointing Game) and undefined
# rank correlation (stability), so it isn't a meaningful explanation at all
# for that image.
DEGENERATE_HEATMAP_MAX = 1e-8

# Set once the first degenerate-heatmap image is actually saved to disk, so
# we only ever write one example figure per run instead of one per occurrence.
_degenerate_example_saved = False


def _save_degenerate_example(image_tensor, heatmaps, target_class, class_names, fig_dir):
    """Saves a side-by-side figure of the original image with each method's
    heatmap overlaid, for the FIRST image that trips the degenerate-heatmap
    exclusion. This is purely diagnostic/illustrative -- it plays no role in
    any metric -- and exists so the degenerate-heatmap finding discussed in
    the report (Section 6.1) can be shown, not just described.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)

    # Undo ImageNet normalization to get a displayable [0, 1] image.
    mean = torch.tensor(IMAGENET_MEAN, device=image_tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image_tensor.device).view(1, 3, 1, 1)
    img = (image_tensor * std + mean).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()

    method_names = list(heatmaps.keys())
    fig, axes = plt.subplots(1, len(method_names), figsize=(4 * len(method_names), 4))
    if len(method_names) == 1:
        axes = [axes]
    class_label = class_names[target_class] if class_names else str(target_class)
    fig.suptitle(f"Degenerate-heatmap example -- predicted class: {class_label}")
    for ax, name in zip(axes, method_names):
        hm = heatmaps[name]
        ax.imshow(img)
        ax.imshow(hm, cmap="jet", alpha=0.5, vmin=0, vmax=max(hm.max(), 1e-6))
        ax.set_title(f"{name} (max={hm.max():.2e})")
        ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(fig_dir, "degenerate_scorecam_example.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved degenerate-heatmap example figure to {out_path}")


def load_model(checkpoint_path, device):
    # weights_only=False: PyTorch >=2.6 defaults torch.load to weights_only=True,
    # which rejects this checkpoint because it stores class_names (list of str)
    # and history (dict) alongside the tensors, not just tensor data. The
    # checkpoint is one we saved ourselves via train.py, so it's trusted --
    # explicitly opting back into full unpickling is safe here.
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(num_classes=len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt["class_names"]


def run_evaluation(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_model(args.checkpoint, device)
    target_layer = get_target_layer(model)

    dataset = get_xai_eval_dataset(root=args.data_root)
    subset_indices = get_fixed_xai_subset_indices(len(dataset), n_samples=args.n_samples)
    print(f"Evaluating on {len(subset_indices)} fixed, seeded test images "
          f"(same subset for every method/metric).")

    # results[method_name] = list of per-image metric dicts
    results = {name: [] for name in METHODS}
    # curves[method_name]["insertion"/"deletion"] = list of per-image confidence
    # arrays (same length for every image/method since image size is fixed at
    # 224x224 and the step schedule is a fixed % of pixels -- see faithfulness.py).
    curves = {name: {"insertion": [], "deletion": []} for name in METHODS}
    ins_fractions, del_fractions = None, None
    n_misclassified_excluded = 0
    n_degenerate_excluded = 0

    for i, idx in enumerate(subset_indices):
        # NOTE: OxfordIIITPet with target_types=("category","segmentation")
        # returns (image, (label, trimap)) -- target is a nested tuple, not
        # three flat items.
        image, (label, trimap) = dataset[idx]
        image_tensor = image.unsqueeze(0).to(device)
        trimap_array = np.array(trimap)  # raw {1,2,3} trimap

        with torch.no_grad():
            pred = model(image_tensor).argmax(dim=1).item()

        # Per blueprint: only score localization/faithfulness on CORRECT
        # predictions, to avoid conflating "bad classifier" with "bad explanation".
        if pred != label:
            n_misclassified_excluded += 1
            continue

        target_class = pred  # explain the model's own decision, not the GT label

        # Compute every method's heatmap BEFORE committing to any metrics.
        # If ANY method produces a degenerate (effectively all-zero) heatmap
        # on this image -- most commonly Score-CAM, when no channel-mask
        # increases the target-class confidence above the unmasked baseline
        # -- exclude the image from ALL THREE methods symmetrically. Silently
        # keeping the image only for the non-degenerate methods would violate
        # the "same subset for every method" fairness requirement and would
        # let one method's failure mode skew just its own numbers instead of
        # being visible as a shared exclusion.
        heatmaps = {name: cam_fn(model, target_layer, image_tensor, target_class)
                    for name, cam_fn in METHODS.items()}
        if any(hm.max() <= DEGENERATE_HEATMAP_MAX for hm in heatmaps.values()):
            n_degenerate_excluded += 1
            global _degenerate_example_saved
            if not _degenerate_example_saved:
                _save_degenerate_example(image_tensor, heatmaps, target_class,
                                          class_names, args.fig_dir)
                _degenerate_example_saved = True
            continue

        for method_name, cam_fn in METHODS.items():
            heatmap = heatmaps[method_name]

            ins_frac, ins_conf, ins_auc = insertion_curve(model, image_tensor, heatmap, target_class, device)
            del_frac, del_conf, del_auc = deletion_curve(model, image_tensor, heatmap, target_class, device)
            conf_drop = confidence_drop(model, image_tensor, heatmap, target_class, device)

            # Fraction axis is identical across all images/methods (fixed
            # image size + fixed step schedule), so it's only stored once.
            if ins_fractions is None:
                ins_fractions, del_fractions = ins_frac, del_frac
            curves[method_name]["insertion"].append(ins_conf)
            curves[method_name]["deletion"].append(del_conf)
            loc = localization_metrics(heatmap, trimap_array, top_percent=0.20)
            stability = stability_check(model, cam_fn, target_layer, image_tensor,
                                         target_class, device)

            results[method_name].append({
                "image_idx": idx,
                "insertion_auc": ins_auc,
                "deletion_auc": del_auc,
                "confidence_drop": conf_drop,
                "iou": loc["iou"],
                "dice": loc["dice"],
                "pointing_game": loc["pointing_game"],
                "stability_rank_corr": stability[0] if stability else None,
                "stability_ssim": stability[1] if stability else None,
            })

        if (i + 1) % 20 == 0:
            print(f"  processed {i+1}/{len(subset_indices)} images")

    print(f"\nExcluded {n_misclassified_excluded} misclassified image(s) and "
          f"{n_degenerate_excluded} degenerate-heatmap image(s) "
          f"(out of {len(subset_indices)} total). "
          f"{len(subset_indices) - n_misclassified_excluded - n_degenerate_excluded} scored.")

    summary = summarize_results(results)
    save_results(results, summary, args.out_dir, len(subset_indices),
                 n_misclassified_excluded, n_degenerate_excluded)
    save_curves(curves, ins_fractions, del_fractions, args.out_dir)

    # Sanity check on a small diagnostic subset (separate, smaller sample).
    run_sanity_checks(model, dataset, subset_indices[:args.n_sanity], target_layer,
                       device, args.out_dir)

    # Every figure that doesn't need a live model (bar charts, insertion/
    # deletion curves, sanity-check panel) is generated straight from the
    # artifacts just written. The qualitative heatmap grid needs a live
    # model/dataset and is produced separately by generate_qualitative_figure.py.
    import visualize
    visualize.generate_all_xai_figures(args.out_dir, args.fig_dir)

    return summary


def _non_null_values(records, key):
    """Values for `key` across records, excluding both None (e.g. stability
    skipped because a perturbation flipped the prediction) and NaN (e.g.
    scipy.stats.spearmanr on a degenerate/constant array). np.array(...).mean()
    propagates a single NaN to the WHOLE aggregate silently, so NaN has to be
    filtered explicitly -- it is not equivalent to None here.
    """
    vals = [r[key] for r in records if r[key] is not None]
    vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
    return np.array(vals)


def summarize_results(results):
    summary = {}
    for method_name, records in results.items():
        if not records:
            continue
        metric_keys = ["insertion_auc", "deletion_auc", "confidence_drop",
                        "iou", "dice", "pointing_game",
                        "stability_rank_corr", "stability_ssim"]
        valid = {k: _non_null_values(records, k) for k in metric_keys}
        n_excluded_nan = {k: len(records) - len(valid[k]) for k in metric_keys}

        summary[method_name] = {
            "n": len(records),
            "insertion_auc": float(valid["insertion_auc"].mean()) if len(valid["insertion_auc"]) else None,
            "deletion_auc": float(valid["deletion_auc"].mean()) if len(valid["deletion_auc"]) else None,
            "confidence_drop": float(valid["confidence_drop"].mean()) if len(valid["confidence_drop"]) else None,
            "iou": float(valid["iou"].mean()) if len(valid["iou"]) else None,
            "dice": float(valid["dice"].mean()) if len(valid["dice"]) else None,
            "pointing_game_acc": float(valid["pointing_game"].mean()) if len(valid["pointing_game"]) else None,
            "stability_rank_corr": float(valid["stability_rank_corr"].mean()) if len(valid["stability_rank_corr"]) else None,
            "stability_ssim": float(valid["stability_ssim"].mean()) if len(valid["stability_ssim"]) else None,
            # Per-metric count of images dropped from THIS method's average
            # due to a None/NaN value (e.g. stability skipped by the
            # prediction-flip guardrail, or a NaN rank correlation). Distinct
            # from the shared misclassified/degenerate-heatmap exclusions
            # logged once at the top level of summary_table.json.
            "n_excluded_nan_or_none": {k: n_excluded_nan[k] for k in metric_keys if n_excluded_nan[k] > 0},
        }
    return summary


def save_results(results, summary, out_dir, n_subset_total,
                  n_misclassified_excluded, n_degenerate_excluded):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "per_image_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    output = {
        "exclusions": {
            "subset_size": n_subset_total,
            "misclassified_excluded": n_misclassified_excluded,
            "degenerate_heatmap_excluded": n_degenerate_excluded,
            "note": "misclassified and degenerate-heatmap exclusions are "
                    "shared across all three methods (same subset for every "
                    "method); n_excluded_nan_or_none per method below is "
                    "on top of that and is metric-specific.",
        },
        "methods": summary,
    }
    with open(os.path.join(out_dir, "summary_table.json"), "w") as f:
        json.dump(output, f, indent=2)

    print("\n=== FINAL COMPARISON TABLE ===")
    header = f"{'Method':<12}{'InsAUC↑':<10}{'DelAUC↓':<10}{'ConfDrop↑':<11}{'IoU↑':<8}{'Dice↑':<8}{'Point↑':<8}{'Stab↑':<8}"
    print(header)

    def _fmt(v):
        return f"{v:.3f}" if v is not None else "n/a"

    for method, s in summary.items():
        row = (f"{method:<12}{_fmt(s['insertion_auc']):<10}{_fmt(s['deletion_auc']):<10}"
               f"{_fmt(s['confidence_drop']):<11}{_fmt(s['iou']):<8}{_fmt(s['dice']):<8}"
               f"{_fmt(s['pointing_game_acc']):<8}{_fmt(s['stability_rank_corr']):<8}")
        print(row)
        if s["n_excluded_nan_or_none"]:
            print(f"    (excluded from per-metric average: {s['n_excluded_nan_or_none']})")


def save_curves(curves, ins_fractions, del_fractions, out_dir):
    """Saves full insertion/deletion confidence curves (not just their AUCs)
    to a single .npz so visualize.plot_insertion_deletion_curves can draw the
    mean +/- std overlay plot from section 13 without re-running the model.
    """
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "insertion_fractions": np.array(ins_fractions),
        "deletion_fractions": np.array(del_fractions),
    }
    for method_name, d in curves.items():
        if d["insertion"]:
            payload[f"{method_name}__insertion"] = np.stack(d["insertion"])
        if d["deletion"]:
            payload[f"{method_name}__deletion"] = np.stack(d["deletion"])
    path = os.path.join(out_dir, "curves.npz")
    np.savez(path, **payload)
    print(f"  saved {path}")


def run_sanity_checks(model, dataset, indices, target_layer_ignored, device, out_dir):
    """Diagnostic-only: cascading model-randomization check, small subset,
    reported separately from the main comparison table.
    """
    from resnet import get_target_layer as target_layer_getter

    print(f"\nRunning model-randomization sanity check on {len(indices)} images...")
    sanity_results = {name: [] for name in METHODS}

    for idx in indices:
        image, (label, _mask) = dataset[idx]
        image_tensor = image.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(image_tensor).argmax(dim=1).item()

        for method_name, cam_fn in METHODS.items():
            _, similarities = cascading_randomization_check(
                model, cam_fn, target_layer_getter, image_tensor, pred, device)
            sanity_results[method_name].append(similarities)

    # Average similarity-to-trained-heatmap at each cascade step, per method.
    from robustness import CASCADE_LAYERS
    sanity_summary = {}
    for method_name, records in sanity_results.items():
        sanity_summary[method_name] = {}
        for layer in CASCADE_LAYERS:
            corrs = [r[layer]["rank_corr"] for r in records]
            sanity_summary[method_name][layer] = float(np.nanmean(corrs))

    with open(os.path.join(out_dir, "sanity_check_summary.json"), "w") as f:
        json.dump(sanity_summary, f, indent=2)

    print("\n=== SANITY CHECK: rank-correlation to trained-model heatmap ===")
    print("(should drop sharply once layer4 is randomized -- if it doesn't, that")
    print(" method's heatmap may not actually depend on the learned weights)")
    print(f"{'Method':<12}" + "".join(f"{layer:<10}" for layer in CASCADE_LAYERS))
    for method, layer_scores in sanity_summary.items():
        print(f"{method:<12}" + "".join(f"{layer_scores[l]:<10.3f}" for l in CASCADE_LAYERS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data_files",
                         help="Where the Oxford-IIIT Pet dataset files (images + trimaps) "
                              "get downloaded/cached.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/resnet18_pet.pt")
    parser.add_argument("--n-samples", type=int, default=300,
                         help="Fixed eval subset size for main comparison table")
    parser.add_argument("--n-sanity", type=int, default=15,
                         help="Subset size for the (expensive) sanity check")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--fig-dir", type=str, default="figures")
    args = parser.parse_args()
    run_evaluation(args)
