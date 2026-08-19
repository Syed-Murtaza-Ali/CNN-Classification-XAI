"""
All plots required by the project blueprint (section 13), in one place:

  1. Training/validation loss & accuracy curves      -> plot_training_curves
  2. Confusion matrix (test set)                      -> plot_confusion_matrix
  3. ROC curves per class + macro/micro                -> plot_roc_curves
  4. Qualitative grid: image | GT mask | 3 heatmaps    -> plot_qualitative_grid
  5. Insertion/deletion curves (mean +/- std, overlay) -> plot_insertion_deletion_curves
  6. Bar charts for IoU / Dice / Pointing Game         -> plot_metric_bar_charts
  7. Sanity-check (cascading randomization) panel      -> plot_sanity_check

`generate_all_xai_figures` is the single entry point called at the end of
evaluate_xai.py: it reads the JSON/NPZ artifacts written by that script and
produces every plot that doesn't require re-running the model.

All functions are also safely importable/callable standalone, e.g. from a
Colab notebook, for iterating on figures without re-running evaluation.
"""

import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless-safe; Colab still renders inline via %matplotlib inline
import matplotlib.pyplot as plt

METHOD_COLORS = {
    "GradCAM": "#1f77b4",
    "GradCAM++": "#ff7f0e",
    "ScoreCAM": "#2ca02c",
}


def _savefig(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")
    return path


# ---------------------------------------------------------------------------
# 1. Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    fig.suptitle("ResNet-18 fine-tuning on Oxford-IIIT Pet")
    fig.tight_layout()
    return _savefig(fig, out_dir, "training_curves.png")


# ---------------------------------------------------------------------------
# 2. Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm, class_names, out_dir, normalize=True):
    cm = np.array(cm, dtype=float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_display = cm / row_sums
    else:
        cm_display = cm

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_display, cmap="Blues", vmin=0, vmax=1 if normalize else cm_display.max())
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix" + (" (row-normalized)" if normalize else ""))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return _savefig(fig, out_dir, "confusion_matrix.png")


# ---------------------------------------------------------------------------
# 3. ROC curves
# ---------------------------------------------------------------------------

def plot_roc_curves(y_true, y_probs, class_names, out_dir, n_classes_to_label=5):
    """Per-class one-vs-rest ROC + macro/micro average.

    Only a handful of classes are labeled individually in the legend (else
    37 lines makes the legend unreadable); all 37 are still drawn faintly.
    """
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # micro-average
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # macro-average
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    fig, ax = plt.subplots(figsize=(7, 6))
    # faint per-class lines
    for i in range(n_classes):
        ax.plot(fpr[i], tpr[i], color="grey", alpha=0.15, lw=1)
    # label a few representative classes (best/worst by AUC) for reference
    by_auc = sorted(range(n_classes), key=lambda i: roc_auc[i])
    highlight = by_auc[:n_classes_to_label // 2] + by_auc[-(n_classes_to_label - n_classes_to_label // 2):]
    for i in highlight:
        ax.plot(fpr[i], tpr[i], lw=1.3, label=f"{class_names[i]} (AUC={roc_auc[i]:.2f})")

    ax.plot(fpr["macro"], tpr["macro"], color="navy", lw=2.5,
            label=f"macro-avg (AUC={roc_auc['macro']:.3f})")
    ax.plot(fpr["micro"], tpr["micro"], color="crimson", lw=2.5, linestyle="--",
            label=f"micro-avg (AUC={roc_auc['micro']:.3f})")
    ax.plot([0, 1], [0, 1], color="black", lw=1, linestyle=":")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-rest ROC curves (37 classes; a subset labeled)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return _savefig(fig, out_dir, "roc_curves.png")


# ---------------------------------------------------------------------------
# 4. Qualitative heatmap grid
# ---------------------------------------------------------------------------

def _denormalize(image_tensor, mean, std):
    img = image_tensor.clone().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std) + np.array(mean)
    return np.clip(img, 0, 1)


def plot_qualitative_grid(model, target_layer, dataset, indices, methods_dict,
                            out_dir, mean, std, filename="qualitative_grid.png"):
    """One row per image: original | GT mask | heatmap per method.

    `methods_dict` is xai.cam_methods.METHODS ({"GradCAM": fn, ...}).
    Runs the model itself (needs `model`, `target_layer`, `dataset` live), so
    call this from evaluate_xai.py or a notebook -- it isn't purely a
    file-reading plot like the others.
    """
    import torch

    n_rows = len(indices)
    n_cols = 2 + len(methods_dict)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = ["Image", "GT mask"] + list(methods_dict.keys())
    device = next(model.parameters()).device

    for r, idx in enumerate(indices):
        # dataset returns (image, (label, trimap)) -- see data/dataset.py
        image, (label, trimap) = dataset[idx]
        image_tensor = image.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(image_tensor).argmax(dim=1).item()

        img_np = _denormalize(image, mean, std)
        axes[r, 0].imshow(img_np)
        axes[r, 1].imshow(np.array(trimap), cmap="gray")

        for c, (method_name, cam_fn) in enumerate(methods_dict.items(), start=2):
            heatmap = cam_fn(model, target_layer, image_tensor, pred)
            axes[r, c].imshow(img_np)
            axes[r, c].imshow(heatmap, cmap="jet", alpha=0.5)

        for c in range(n_cols):
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=11)

    fig.tight_layout()
    return _savefig(fig, out_dir, filename)


# ---------------------------------------------------------------------------
# 5. Insertion / deletion curves
# ---------------------------------------------------------------------------

def plot_insertion_deletion_curves(curves_npz_path, out_dir):
    data = np.load(curves_npz_path)
    ins_frac = data["insertion_fractions"]
    del_frac = data["deletion_fractions"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for method, color in METHOD_COLORS.items():
        key = f"{method}__insertion"
        if key in data:
            arr = data[key]  # [n_images, n_steps]
            mean, std = arr.mean(axis=0), arr.std(axis=0)
            axes[0].plot(ins_frac, mean, label=method, color=color)
            axes[0].fill_between(ins_frac, mean - std, mean + std, alpha=0.15, color=color)

        key = f"{method}__deletion"
        if key in data:
            arr = data[key]
            mean, std = arr.mean(axis=0), arr.std(axis=0)
            axes[1].plot(del_frac, mean, label=method, color=color)
            axes[1].fill_between(del_frac, mean - std, mean + std, alpha=0.15, color=color)

    axes[0].set_title("Insertion (higher AUC = better)")
    axes[0].set_xlabel("Fraction inserted")
    axes[0].set_ylabel("Predicted-class probability")
    axes[0].legend()

    axes[1].set_title("Deletion (lower AUC = better)")
    axes[1].set_xlabel("Fraction deleted")
    axes[1].set_ylabel("Predicted-class probability")
    axes[1].legend()

    fig.suptitle("Insertion / deletion curves (mean \u00b1 std over eval subset)")
    fig.tight_layout()
    return _savefig(fig, out_dir, "insertion_deletion_curves.png")


# ---------------------------------------------------------------------------
# 6. Bar charts
# ---------------------------------------------------------------------------

def plot_metric_bar_charts(summary, out_dir):
    methods = list(summary.keys())
    metrics = [("iou", "IoU \u2191"), ("dice", "Dice \u2191"), ("pointing_game_acc", "Pointing game acc \u2191")]

    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    for ax, (key, label) in zip(axes, metrics):
        values = [summary[m][key] for m in methods]
        colors = [METHOD_COLORS.get(m, "gray") for m in methods]
        ax.bar(methods, values, color=colors)
        ax.set_title(label)
        ax.set_ylim(0, 1)
        for i, v in enumerate(values):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)

    fig.tight_layout()
    return _savefig(fig, out_dir, "localization_bar_charts.png")


# ---------------------------------------------------------------------------
# 7. Sanity check (cascading randomization) panel
# ---------------------------------------------------------------------------

def plot_sanity_check(sanity_summary, out_dir):
    from robustness import CASCADE_LAYERS

    fig, ax = plt.subplots(figsize=(7, 5))
    x = list(range(len(CASCADE_LAYERS)))
    for method, color in METHOD_COLORS.items():
        if method not in sanity_summary:
            continue
        y = [sanity_summary[method][layer] for layer in CASCADE_LAYERS]
        ax.plot(x, y, marker="o", label=method, color=color)

    ax.set_xticks(x)
    labels = [f"after randomizing\n{l}" if l != "stem" else "after randomizing\nstem (fully random)"
              for l in CASCADE_LAYERS]
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Rank correlation to trained-model heatmap")
    ax.set_title("Cascading model-randomization sanity check\n"
                  "(similarity should drop sharply once layer4 is randomized, "
                  "and stay low through stem -- the fully-random-network endpoint)")
    ax.axhline(0, color="black", lw=0.8, linestyle=":")
    ax.legend()
    fig.tight_layout()
    return _savefig(fig, out_dir, "sanity_check.png")


# ---------------------------------------------------------------------------
# Entry point used by evaluate_xai.py
# ---------------------------------------------------------------------------

def generate_all_xai_figures(out_dir, fig_dir):
    """Reads the artifacts evaluate_xai.py already wrote to `out_dir` and
    produces every figure that doesn't require re-running the model
    (bar charts, insertion/deletion curves, sanity-check panel).

    The qualitative heatmap grid needs a live model/dataset, so it is NOT
    generated here -- call plot_qualitative_grid directly (see README /
    the Colab notebook for an example) after evaluate_xai.py finishes.
    """
    os.makedirs(fig_dir, exist_ok=True)
    print(f"\nGenerating figures into {fig_dir}/ ...")

    summary_path = os.path.join(out_dir, "summary_table.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            payload = json.load(f)
        # summary_table.json now nests per-method results under "methods"
        # (top level also carries "exclusions": misclassified/degenerate-
        # heatmap counts). Fall back to the old flat shape for compatibility
        # with summary files written before this change.
        summary = payload.get("methods", payload)
        plot_metric_bar_charts(summary, fig_dir)

    curves_path = os.path.join(out_dir, "curves.npz")
    if os.path.exists(curves_path):
        plot_insertion_deletion_curves(curves_path, fig_dir)

    sanity_path = os.path.join(out_dir, "sanity_check_summary.json")
    if os.path.exists(sanity_path):
        with open(sanity_path) as f:
            sanity_summary = json.load(f)
        plot_sanity_check(sanity_summary, fig_dir)
