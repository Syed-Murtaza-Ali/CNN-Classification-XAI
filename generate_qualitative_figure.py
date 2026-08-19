"""
Generates the qualitative comparison figure from the blueprint (section 13):
one row per chosen image, columns = original | GT mask | GradCAM | GradCAM++ | ScoreCAM.

Picks a small mix of images from the fixed XAI eval subset -- some the model
gets right and, if requested, some it gets wrong -- so the figure shows both
"easy" and "hard"/ambiguous cases.

Usage:
    python generate_qualitative_figure.py --checkpoint checkpoints/resnet18_pet.pt --n-examples 6
"""

import argparse

import numpy as np
import torch

from dataset import get_xai_eval_dataset, get_fixed_xai_subset_indices, IMAGENET_MEAN, IMAGENET_STD
from resnet import build_model, get_target_layer
from cam_methods import METHODS
import visualize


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


def pick_examples(model, dataset, subset_indices, n_correct, n_incorrect, device):
    correct, incorrect = [], []
    with torch.no_grad():
        for idx in subset_indices:
            # dataset returns (image, (label, trimap)) -- nested target tuple,
            # same as everywhere else in this codebase (see data/dataset.py).
            image, (label, _trimap) = dataset[idx]
            pred = model(image.unsqueeze(0).to(device)).argmax(dim=1).item()
            (correct if pred == label else incorrect).append(idx)
            if len(correct) >= n_correct and len(incorrect) >= n_incorrect:
                break
    return correct[:n_correct] + incorrect[:n_incorrect]


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_model(args.checkpoint, device)
    target_layer = get_target_layer(model)

    dataset = get_xai_eval_dataset(root=args.data_root)
    subset_indices = get_fixed_xai_subset_indices(len(dataset), n_samples=args.pool_size)

    n_incorrect = max(1, args.n_examples // 3)
    n_correct = args.n_examples - n_incorrect
    example_indices = pick_examples(model, dataset, subset_indices, n_correct, n_incorrect, device)

    if not example_indices:
        raise RuntimeError("Could not find any examples -- check the checkpoint/dataset paths.")

    visualize.plot_qualitative_grid(
        model, target_layer, dataset, example_indices, METHODS,
        args.fig_dir, IMAGENET_MEAN, IMAGENET_STD,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data_files")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/resnet18_pet.pt")
    parser.add_argument("--n-examples", type=int, default=6)
    parser.add_argument("--pool-size", type=int, default=300,
                         help="Must match --n-samples used in evaluate_xai.py so "
                              "we search within the SAME fixed subset")
    parser.add_argument("--fig-dir", type=str, default="figures")
    args = parser.parse_args()
    main(args)
