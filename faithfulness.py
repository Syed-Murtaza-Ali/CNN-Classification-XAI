"""
Faithfulness metrics: Insertion AUC, Deletion AUC, Confidence Drop.

Fairness requirements enforced here (must be identical across all XAI methods):
- Same baseline for insertion: heavily blurred image (not black), since a
  black image is a different, artificial kind of out-of-distribution input.
- Same step schedule: fixed percentage per step.
- Same ranking rule: pixels/regions ranked by heatmap value, ties broken consistently.
- Metric tracked: softmax probability of the ORIGINALLY PREDICTED class.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import GaussianBlur

STEP_FRACTION = 0.02   # 2% of pixels revealed/removed per step
BLUR_KERNEL = 51
BLUR_SIGMA = 20.0


def get_blurred_baseline(image_tensor):
    blur = GaussianBlur(kernel_size=BLUR_KERNEL, sigma=BLUR_SIGMA)
    return blur(image_tensor)


def _ranked_pixel_order(heatmap):
    """Returns flat pixel indices ranked from highest to lowest heatmap value."""
    flat = heatmap.flatten()
    order = np.argsort(-flat)  # descending
    return order


@torch.no_grad()
def insertion_curve(model, image_tensor, heatmap, target_class, device):
    """Start from blurred baseline, progressively reveal pixels ranked by heatmap.
    Returns (fractions, confidences) and the AUC.
    """
    H, W = heatmap.shape
    n_pixels = H * W
    order = _ranked_pixel_order(heatmap)
    step_size = max(1, int(n_pixels * STEP_FRACTION))

    baseline = get_blurred_baseline(image_tensor.clone())
    current = baseline.clone()
    original_flat = image_tensor.view(image_tensor.shape[1], -1)  # [3, H*W]
    current_flat = current.view(current.shape[1], -1)

    fractions, confidences = [0.0], []
    out = model(current)
    confidences.append(torch.softmax(out, dim=1)[0, target_class].item())

    revealed = 0
    while revealed < n_pixels:
        end = min(revealed + step_size, n_pixels)
        idx = order[revealed:end]
        current_flat[:, idx] = original_flat[:, idx]
        revealed = end

        out = model(current_flat.view_as(current))
        conf = torch.softmax(out, dim=1)[0, target_class].item()
        confidences.append(conf)
        fractions.append(revealed / n_pixels)

    auc = np.trapz(confidences, fractions)
    return np.array(fractions), np.array(confidences), auc


@torch.no_grad()
def deletion_curve(model, image_tensor, heatmap, target_class, device):
    """Start from original image, progressively remove (blur toward baseline)
    pixels ranked by heatmap. Returns (fractions, confidences) and the AUC.
    """
    H, W = heatmap.shape
    n_pixels = H * W
    order = _ranked_pixel_order(heatmap)
    step_size = max(1, int(n_pixels * STEP_FRACTION))

    baseline = get_blurred_baseline(image_tensor.clone())
    baseline_flat = baseline.view(baseline.shape[1], -1)
    current = image_tensor.clone()
    current_flat = current.view(current.shape[1], -1)

    fractions, confidences = [0.0], []
    out = model(current)
    confidences.append(torch.softmax(out, dim=1)[0, target_class].item())

    removed = 0
    while removed < n_pixels:
        end = min(removed + step_size, n_pixels)
        idx = order[removed:end]
        current_flat[:, idx] = baseline_flat[:, idx]
        removed = end

        out = model(current_flat.view_as(current))
        conf = torch.softmax(out, dim=1)[0, target_class].item()
        confidences.append(conf)
        fractions.append(removed / n_pixels)

    auc = np.trapz(confidences, fractions)
    return np.array(fractions), np.array(confidences), auc


@torch.no_grad()
def confidence_drop(model, image_tensor, heatmap, target_class, device, top_fraction=0.2):
    """Single-shot: mask the top-k% region (by heatmap value) once, measure
    confidence drop vs. the original image. Complements the full deletion curve.
    """
    out_orig = model(image_tensor)
    conf_orig = torch.softmax(out_orig, dim=1)[0, target_class].item()

    H, W = heatmap.shape
    n_pixels = H * W
    n_top = int(n_pixels * top_fraction)
    order = _ranked_pixel_order(heatmap)
    top_idx = order[:n_top]

    baseline = get_blurred_baseline(image_tensor.clone())
    baseline_flat = baseline.view(baseline.shape[1], -1)
    masked = image_tensor.clone()
    masked_flat = masked.view(masked.shape[1], -1)
    masked_flat[:, top_idx] = baseline_flat[:, top_idx]

    out_masked = model(masked_flat.view_as(masked))
    conf_masked = torch.softmax(out_masked, dim=1)[0, target_class].item()

    return conf_orig - conf_masked
