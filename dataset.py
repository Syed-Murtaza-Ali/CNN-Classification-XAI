"""
Oxford-IIIT Pet dataset loading, stratified splitting, and preprocessing.

Design decisions (see project blueprint):
- Uses torchvision's built-in OxfordIIITPet dataset (images + trimap segmentations).
- Official trainval/test split is respected; test set is only touched at final evaluation.
- trainval is further split into train/val, stratified by class (37 breeds).
- A separate, small, FIXED, seeded subset of the test set is carved out for XAI
  evaluation (insertion/deletion/localization/stability) so every XAI method is
  evaluated on the identical set of images.
"""

import random
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGE_SIZE = 224

SEED = 42


def get_train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transform():
    """Deterministic transform used for val/test AND for all XAI work.

    Must stay deterministic (no random crop/flip) so that heatmaps line up
    pixel-for-pixel with the ground-truth trimap masks.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_mask_transform():
    """Resize trimap masks with NEAREST interpolation (never interpolate labels)."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=transforms.InterpolationMode.NEAREST),
    ])


def _xai_target_transform(target):
    """Applied to the (label, trimap) target pair returned when
    target_types=("category", "segmentation").

    CRITICAL: heatmaps from cam_methods.py are upsampled to IMAGE_SIZE x
    IMAGE_SIZE to match the (resized) input image. The raw trimap PIL image
    is still at the ORIGINAL photo resolution, so without this resize every
    IoU/Dice/Pointing-Game computation would be comparing arrays of two
    different shapes (a crash, or worse, a silent broadcasting bug). This
    keeps trimap resolution locked to the same IMAGE_SIZE x IMAGE_SIZE grid
    as the heatmaps, using NEAREST so label values {1,2,3} are preserved
    exactly (no interpolated/fractional class values).
    """
    label, trimap = target
    trimap = get_mask_transform()(trimap)
    return label, trimap


def stratified_split(dataset, val_fraction=0.2, seed=SEED):
    """Split a dataset into train/val indices, stratified by class label."""
    class_to_indices = defaultdict(list)
    for idx in range(len(dataset)):
        # OxfordIIITPet exposes ._labels directly; avoids loading every image just to split.
        label = dataset._labels[idx]
        class_to_indices[label].append(idx)

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for label, indices in class_to_indices.items():
        indices = indices.copy()
        rng.shuffle(indices)
        n_val = max(1, int(len(indices) * val_fraction))
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])

    return train_idx, val_idx


def get_datasets(root="./data_files"):
    """Returns train_ds, val_ds, test_ds (classification-only, no masks)."""
    trainval_full = OxfordIIITPet(
        root=root, split="trainval", target_types="category",
        transform=get_train_transform(), download=True,
    )
    # Separate instance with eval transform, sharing the same underlying indices,
    # so val gets deterministic preprocessing.
    trainval_eval = OxfordIIITPet(
        root=root, split="trainval", target_types="category",
        transform=get_eval_transform(), download=False,
    )
    test_ds = OxfordIIITPet(
        root=root, split="test", target_types="category",
        transform=get_eval_transform(), download=False,
    )

    train_idx, val_idx = stratified_split(trainval_full, val_fraction=0.2)
    train_ds = Subset(trainval_full, train_idx)
    val_ds = Subset(trainval_eval, val_idx)

    class_names = trainval_full.classes
    return train_ds, val_ds, test_ds, class_names


def get_xai_eval_dataset(root="./data_files"):
    """Dataset variant for XAI evaluation.

    __getitem__ returns (image_tensor, (label, trimap_mask)) -- note the
    NESTED tuple: torchvision's OxfordIIITPet packs every requested
    target_type into a single `target` tuple, it does not return them as
    separate positional items. trimap_mask has already been resized to
    IMAGE_SIZE x IMAGE_SIZE (NEAREST) by _xai_target_transform so it lines
    up pixel-for-pixel with any heatmap produced by xai/cam_methods.py.
    """
    ds = OxfordIIITPet(
        root=root, split="test", target_types=("category", "segmentation"),
        transform=get_eval_transform(), target_transform=_xai_target_transform,
        download=False,
    )
    return ds


def get_fixed_xai_subset_indices(dataset_len, n_samples=300, seed=SEED):
    """Fixed, seeded random subset of test-set indices.

    THE SAME indices must be reused for every XAI method and every metric
    (insertion, deletion, IoU, Dice, pointing game, stability). This is a
    hard fairness requirement from the project blueprint.
    """
    rng = np.random.RandomState(seed)
    n_samples = min(n_samples, dataset_len)
    indices = rng.choice(dataset_len, size=n_samples, replace=False)
    return sorted(indices.tolist())
