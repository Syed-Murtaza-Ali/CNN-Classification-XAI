"""
Localization metrics against Oxford-IIIT Pet trimap segmentation masks.

Thresholding strategy (see blueprint section 11 -- applied IDENTICALLY to all
three XAI methods, no exceptions):
  1. Normalize heatmap to [0,1] (already done by cam_methods._normalize).
  2. Binarize at a fixed PERCENTILE (default: top 20% of pixel values), not a
     fixed intensity threshold -- this is scale-invariant across methods whose
     raw heatmap magnitudes may differ.
  3. Report a sensitivity check at 15% / 20% / 30% to show stability of results.

Trimap -> binary foreground conversion:
  Oxford-IIIT Pet trimaps: 1 = foreground (pet), 2 = background, 3 = boundary/undefined.
  We treat classes {1, 3} as foreground (including the boundary) -- excluding the
  boundary tends to artificially inflate IoU near object edges.
"""

import numpy as np


def trimap_to_foreground_mask(trimap_array):
    """trimap_array: np.ndarray of raw trimap values {1,2,3}. Returns binary mask."""
    return np.isin(trimap_array, [1, 3]).astype(np.uint8)


def heatmap_to_binary_mask(heatmap, top_percent=0.20):
    """Threshold at the given top percentile of heatmap values (heatmap in [0,1])."""
    threshold = np.percentile(heatmap, 100 * (1 - top_percent))
    return (heatmap >= threshold).astype(np.uint8)


def compute_iou(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 0.0
    return intersection / union


def compute_dice(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    denom = pred_mask.sum() + gt_mask.sum()
    if denom == 0:
        return 0.0
    return 2 * intersection / denom


def pointing_game_hit(heatmap, gt_mask):
    """1 if the single highest-attribution pixel falls inside the ground-truth
    foreground mask, else 0. No thresholding needed -- argmax only."""
    idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    return int(gt_mask[idx] == 1)


def localization_metrics(heatmap, gt_trimap, top_percent=0.20):
    gt_mask = trimap_to_foreground_mask(gt_trimap)
    pred_mask = heatmap_to_binary_mask(heatmap, top_percent=top_percent)
    return {
        "iou": compute_iou(pred_mask, gt_mask),
        "dice": compute_dice(pred_mask, gt_mask),
        "pointing_game": pointing_game_hit(heatmap, gt_mask),
    }
