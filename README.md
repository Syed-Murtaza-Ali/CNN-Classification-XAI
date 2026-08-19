# CNN Classification + XAI Method Comparison on Oxford-IIIT Pet

Fine-tunes a ResNet-18 classifier on Oxford-IIIT Pet, then compares three
CAM-family explanation methods (Grad-CAM, Grad-CAM++, Score-CAM) on
faithfulness (insertion/deletion/confidence-drop), localization against the
trimap masks (IoU/Dice/Pointing Game), stability under small perturbations,
and a model-randomization sanity check.

See the [project report](XAI_Project_Report.pdf) for the full reasoning
behind each design decision referenced below.

## Project structure

Flat layout — every module lives in one folder, no subpackages:

```
pet_xai/
├── dataset.py                     # Oxford-IIIT Pet loading, stratified split, fixed XAI subset
├── resnet.py                      # ResNet-18 build + shared target layer (layer4[-1])
├── cam_methods.py                 # Grad-CAM, Grad-CAM++, Score-CAM (from scratch, shared interface)
├── classification_metrics.py      # accuracy, P/R/F1 (macro+weighted), ROC-AUC
├── faithfulness.py                # insertion/deletion AUC, confidence drop
├── localization.py                # IoU, Dice, Pointing Game vs. trimap
├── robustness.py                  # stability check + cascading randomization sanity check
├── train.py                       # fine-tune ResNet-18
├── evaluate_classification.py     # test-set classification report + plots
├── evaluate_xai.py                # main XAI comparison (all 3 methods, all metrics)
├── generate_qualitative_figure.py # image | GT mask | 3 heatmaps grid
├── visualize.py                   # all plotting functions
└── requirements.txt
```

## Setup (Google Colab)

```python
!git clone <your-repo-url>   # or upload/unzip pet_xai/ into the Colab filesystem
%cd pet_xai
!pip install -r requirements.txt
```

Make sure the Colab runtime has a GPU: **Runtime → Change runtime type → GPU**.

The Oxford-IIIT Pet dataset (~800MB) downloads automatically on first run via
`torchvision.datasets.OxfordIIITPet(..., download=True)` — no manual step
needed, as long as Colab has internet access (it does; this was only
unavailable in the sandbox this code was written in).

## Run order

```bash
# 1. Fine-tune ResNet-18 (saves best-val-acc checkpoint)
python train.py --epochs 20 --lr 1e-4 --batch-size 32 --out checkpoints/resnet18_pet.pt

# 2. Classification evaluation on the held-out test set
python evaluate_classification.py --checkpoint checkpoints/resnet18_pet.pt
# -> outputs/classification_report.json
# -> figures/confusion_matrix.png, roc_curves.png, training_curves.png

# 3. Main XAI comparison: all 3 methods, all metrics, fixed seeded subset
python evaluate_xai.py --checkpoint checkpoints/resnet18_pet.pt --n-samples 300
# -> outputs/per_image_results.json, summary_table.json, curves.npz, sanity_check_summary.json
# -> figures/localization_bar_charts.png, insertion_deletion_curves.png, sanity_check.png
# -> prints the final comparison table (incl. stability) and the sanity-check table

# 4. Qualitative heatmap grid (a few representative images)
python generate_qualitative_figure.py --checkpoint checkpoints/resnet18_pet.pt --n-examples 6
# -> figures/qualitative_grid.png
```

All four scripts accept `--data-root` (default `./data_files`) and
`--out-dir` / `--fig-dir` for output locations. **Do not** pass `--data-root
./data`— it collides with the `data/` Python package in this repo.

## Key methodological choices (see [project report](XAI_Project_Report.pdf) for full justification)

- **Target layer**: `model.layer4[-1]` for all three CAM methods — identical
  across methods so differences reflect the *method*, not *where it looks*.
- **XAI eval subset**: a single fixed, seeded (`seed=42`) random sample of
  the test split (default 300 images), reused identically for every method
  and every metric. Only images the model classifies **correctly** are
  scored, to avoid conflating classifier errors with explanation quality.
- **Target class explained**: the model's own **predicted** class, not the
  ground-truth label.
- **Insertion/deletion baseline**: heavily blurred image (Gaussian, kernel
  51, σ=20), not black, to avoid black-image OOD artifacts. Step size: 2%
  of pixels per step, ranked by heatmap value, AUC over the fraction axis.
- **Localization**: trimap → foreground mask treats both class 1 (pet) and
  class 3 (boundary) as foreground. Heatmap → binary mask uses top-20%
  percentile thresholding (scale-invariant across methods).
- **Stability metric**: Spearman rank correlation + SSIM between heatmaps
  before/after small Gaussian noise (σ=0.02); images where the perturbation
  flips the prediction are excluded (a changed heatmap there is *correct*
  behavior, not instability).
- **Sanity check**: cascading model-randomization (Adebayo et al.), from
  `fc` back through `layer4 → layer3 → layer2 → layer1 → stem` (`stem` =
  `conv1`+`bn1` together — ResNet-18 exposes these as two top-level modules,
  grouped here so the cascade actually reaches a fully-random network; an
  earlier version stopped at `layer1` and left the pretrained stem in place,
  which showed up as similarity partially recovering instead of continuing
  to decay), on a small (15 image) diagnostic subset. Reported as a
  supplementary figure, not folded into the main comparison table — this is
  a validity check on the methods, not a performance comparison between them.
- **Degenerate heatmaps**: Score-CAM occasionally produces an all-zero
  heatmap for an image (when no channel-mask raises the target-class
  confidence above the unmasked baseline). Any image where *any* method
  produces such a heatmap is excluded from **all three** methods' metrics
  for that image — not just the method that degenerated — to preserve the
  fixed-subset fairness requirement. Counts are logged in
  `summary_table.json` under `"exclusions"`.
- **Global seeding**: `train.py --seed` (defaults to the same `SEED=42` used
  for the data split and XAI subset) seeds Python/NumPy/PyTorch RNGs and the
  training `DataLoader`'s shuffle order, so a full run is reproducible
  end-to-end, not just the split/subset selection.

## Notes on this codebase

- Grad-CAM/Grad-CAM++ need gradients (they backprop to the hooked layer),
  so those two functions are *not* wrapped in `torch.no_grad()`. Score-CAM
  is gradient-free and is `@torch.no_grad()`-decorated. All three still
  share the exact same `(model, target_layer, image_tensor, target_class,
  image_size)` call signature (`xai.cam_methods.METHODS`).
- `dataset[idx]` for the XAI-eval dataset variant returns a **nested**
  tuple: `(image_tensor, (label, trimap_mask))` — this is how
  `torchvision.datasets.OxfordIIITPet` packs multiple `target_types`, not
  three flat items. Every call site in this repo already unpacks it
  correctly; keep that in mind if you add new code that touches this
  dataset.
- Score-CAM is the expensive one (~512 forward passes/image on
  ResNet-18's layer4, batched internally at `batch_size=32`). Expect
  `evaluate_xai.py` to spend most of its time there; reduce `--n-samples`
  for a faster smoke test before committing to a full 300-image run.
- `summary_table.json` aggregates per-metric averages with NaN/None values
  filtered explicitly (not just `.mean()`), since a single `NaN` — e.g. from
  `scipy.stats.spearmanr` on a degenerate/constant heatmap — otherwise
  silently propagates to the whole average. Per-method exclusion counts are
  logged under `"n_excluded_nan_or_none"`.
