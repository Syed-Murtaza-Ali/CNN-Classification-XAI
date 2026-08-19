"""
Two additions to the base methodology, agreed after blueprint review:

1. Stability/robustness metric (category D): does a small, prediction-preserving
   perturbation change the explanation much? Measured via Spearman rank
   correlation and SSIM between the original and perturbed heatmaps.

2. Model-randomization sanity check (Adebayo et al., "Sanity Checks for
   Saliency Maps"): cascading randomization from the output layer backward,
   checking that heatmaps actually depend on the learned weights. This is a
   DIAGNOSTIC/VALIDITY check, reported as a supplementary figure, not averaged
   into the main comparison table.
"""

import copy

import numpy as np
import torch
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim


# ---------------------------------------------------------------------------
# 1. Stability / robustness metric
# ---------------------------------------------------------------------------

def add_gaussian_noise(image_tensor, sigma=0.02):
    noise = torch.randn_like(image_tensor) * sigma
    return (image_tensor + noise).clamp(
        image_tensor.min().item(), image_tensor.max().item()
    )


def heatmap_similarity(heatmap_a, heatmap_b):
    """Spearman rank correlation + SSIM between two heatmaps (both in [0,1])."""
    rank_corr, _ = spearmanr(heatmap_a.flatten(), heatmap_b.flatten())
    ssim_val = ssim(heatmap_a, heatmap_b, data_range=1.0)
    return rank_corr, ssim_val


def stability_check(model, cam_fn, target_layer, image_tensor, target_class,
                     device, sigma=0.02, image_size=(224, 224)):
    """Returns None if the perturbation flips the prediction (excluded per the
    guardrail in the blueprint -- a changed heatmap is then CORRECT behavior,
    not instability, so it must not be counted).
    Otherwise returns (rank_corr, ssim_val).
    """
    with torch.no_grad():
        orig_pred = model(image_tensor).argmax(dim=1).item()

    perturbed = add_gaussian_noise(image_tensor.clone(), sigma=sigma)

    with torch.no_grad():
        perturbed_pred = model(perturbed).argmax(dim=1).item()

    if perturbed_pred != orig_pred:
        return None  # excluded: perturbation changed the model's decision

    heatmap_orig = cam_fn(model, target_layer, image_tensor, target_class, image_size)
    heatmap_pert = cam_fn(model, target_layer, perturbed, target_class, image_size)

    return heatmap_similarity(heatmap_orig, heatmap_pert)


# ---------------------------------------------------------------------------
# 2. Model-randomization sanity check (Adebayo et al.)
# ---------------------------------------------------------------------------

# Order matters: cascading from the OUTPUT layer backward toward the input,
# progressively randomizing more of the network. "stem" is the final step and
# covers conv1+bn1 -- ResNet-18's named_children() exposes these as two
# separate top-level modules, not one, so they're grouped under a single
# pseudo-step here. Without this step the cascade never actually reaches a
# fully-random network: everything upstream of layer1 (the stem) stays at
# its pretrained ImageNet weights even at the "layer1" end of the cascade,
# which is consistent with heatmap similarity partially recovering after
# layer1 instead of continuing to decay toward a fully-random baseline.
CASCADE_LAYERS = ["fc", "layer4", "layer3", "layer2", "layer1", "stem"]
STEM_MODULE_NAMES = ["conv1", "bn1"]


def randomize_layer(model, layer_name):
    """In-place random re-initialization of all parameters in the named
    module. "stem" randomizes conv1 and bn1 together (see CASCADE_LAYERS).
    """
    children = dict(model.named_children())
    module_names = STEM_MODULE_NAMES if layer_name == "stem" else [layer_name]
    for name in module_names:
        for m in children[name].modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    return model


def cascading_randomization_check(model, cam_fn, target_layer_getter, image_tensor,
                                   target_class, device, image_size=(224, 224)):
    """Returns a dict: {"trained": heatmap, "fc": heatmap, "layer4": heatmap, ...}
    plus similarity-to-original scores at each cascade step.

    IMPORTANT: operates on a DEEP COPY of the model so the trained model used
    for the main experiment is never mutated.
    """
    model_copy = copy.deepcopy(model).to(device)
    model_copy.eval()

    target_layer = target_layer_getter(model_copy)
    heatmap_trained = cam_fn(model_copy, target_layer, image_tensor, target_class, image_size)

    results = {"trained": heatmap_trained}
    similarities = {}

    for layer_name in CASCADE_LAYERS:
        randomize_layer(model_copy, layer_name)
        target_layer = target_layer_getter(model_copy)  # re-fetch (module re-initialized in place, but be safe)
        heatmap = cam_fn(model_copy, target_layer, image_tensor, target_class, image_size)
        results[layer_name] = heatmap
        rank_corr, ssim_val = heatmap_similarity(heatmap_trained, heatmap)
        similarities[layer_name] = {"rank_corr": rank_corr, "ssim": ssim_val}

    return results, similarities
