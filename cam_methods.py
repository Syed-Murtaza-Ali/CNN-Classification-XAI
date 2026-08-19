"""
Grad-CAM, Grad-CAM++, and Score-CAM -- implemented from scratch (not via a
black-box library) so the exact same target layer, same upsampling, and same
normalization is guaranteed across all three, as required for a fair comparison.

All three methods share a common interface:
    heatmap = method(model, target_layer, image_tensor, target_class) -> np.ndarray [H, W] in [0, 1]
"""

import numpy as np
import torch
import torch.nn.functional as F


class ActivationsAndGradients:
    """Hooks a layer to capture its forward activations and backward gradients."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self.bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove(self):
        self.fwd_handle.remove()
        self.bwd_handle.remove()


def _normalize(heatmap):
    heatmap = heatmap - heatmap.min()
    max_val = heatmap.max()
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    return heatmap


def _upsample_to_image(cam, image_size):
    """cam: torch tensor [H_low, W_low] -> np.ndarray [H, W] in [0,1], bilinear upsampled."""
    cam = cam.unsqueeze(0).unsqueeze(0)  # [1,1,h,w]
    cam = F.interpolate(cam, size=image_size, mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    return _normalize(cam)


def grad_cam(model, target_layer, image_tensor, target_class, image_size=(224, 224)):
    hook = ActivationsAndGradients(model, target_layer)
    model.zero_grad()

    output = model(image_tensor)
    score = output[0, target_class]
    score.backward()

    activations = hook.activations[0]      # [C, h, w]
    gradients = hook.gradients[0]          # [C, h, w]
    hook.remove()

    weights = gradients.mean(dim=(1, 2))   # [C] global-average-pooled gradients
    cam = torch.relu((weights[:, None, None] * activations).sum(dim=0))  # [h, w]

    return _upsample_to_image(cam, image_size)


def grad_cam_plusplus(model, target_layer, image_tensor, target_class, image_size=(224, 224)):
    hook = ActivationsAndGradients(model, target_layer)
    model.zero_grad()

    output = model(image_tensor)
    score = output[0, target_class]
    score.backward()

    activations = hook.activations[0]      # [C, h, w]
    gradients = hook.gradients[0]          # [C, h, w]
    hook.remove()

    grad_sq = gradients ** 2
    grad_cube = gradients ** 3
    sum_act = activations.sum(dim=(1, 2), keepdim=True)  # [C,1,1]

    denom = 2 * grad_sq + sum_act * grad_cube
    denom = torch.where(denom != 0, denom, torch.ones_like(denom))
    alpha = grad_sq / denom  # [C,h,w]

    weights = (alpha * torch.relu(gradients)).sum(dim=(1, 2))  # [C]
    cam = torch.relu((weights[:, None, None] * activations).sum(dim=0))  # [h, w]

    return _upsample_to_image(cam, image_size)


@torch.no_grad()
def score_cam(model, target_layer, image_tensor, target_class, image_size=(224, 224), batch_size=32):
    """Gradient-free. One forward pass to get activations, then one forward pass
    PER CHANNEL (batched) with the image masked by that channel's upsampled
    activation map, to see how much each channel-mask increases the target
    class score. Expensive: ~C forward passes for C channels in the layer.
    """
    hook = ActivationsAndGradients(model, target_layer)
    _ = model(image_tensor)
    activations = hook.activations[0]  # [C, h, w]
    hook.remove()

    C = activations.shape[0]
    # Upsample every channel's activation map to image size and min-max normalize each.
    upsampled = F.interpolate(activations.unsqueeze(0), size=image_size,
                               mode="bilinear", align_corners=False)[0]  # [C, H, W]
    masks = torch.zeros_like(upsampled)
    for c in range(C):
        masks[c] = _normalize(upsampled[c])  # _normalize works on tensors too; stays on-device

    base_output = model(image_tensor)
    base_score = torch.softmax(base_output, dim=1)[0, target_class].item()

    channel_weights = torch.zeros(C, device=image_tensor.device)
    for start in range(0, C, batch_size):
        end = min(start + batch_size, C)
        batch_masks = masks[start:end].unsqueeze(1)             # [b,1,H,W]
        masked_images = image_tensor * batch_masks               # broadcast over RGB
        outputs = model(masked_images)
        probs = torch.softmax(outputs, dim=1)[:, target_class]
        channel_weights[start:end] = probs

    weights = torch.relu(channel_weights - base_score)  # only positive contributions
    cam = torch.relu((weights[:, None, None] * activations).sum(dim=0))  # [h, w]

    return _upsample_to_image(cam, image_size)


METHODS = {
    "GradCAM": grad_cam,
    "GradCAM++": grad_cam_plusplus,
    "ScoreCAM": score_cam,
}
