"""
Classification-only evaluation on the held-out Oxford-IIIT Pet test split.

Produces:
  - printed classification report (accuracy, macro/weighted P/R/F1, ROC-AUC)
  - outputs/classification_report.json
  - figures/confusion_matrix.png
  - figures/roc_curves.png
  - figures/training_curves.png (re-plotted from the checkpoint's history,
    in case train.py wasn't run with plotting, e.g. after a Colab restart)

Usage:
    python evaluate_classification.py --checkpoint checkpoints/resnet18_pet.pt
"""

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from dataset import get_datasets
from resnet import build_model
from classification_metrics import get_predictions, compute_classification_report, print_report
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
    return model, ckpt["class_names"], ckpt.get("history")


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, history = load_model(args.checkpoint, device)

    # Only the test split is needed here; get_datasets() also builds
    # train/val but that's cheap relative to a full test-set forward pass.
    _, _, test_ds, _ = get_datasets(root=args.data_root)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    y_true, y_pred, y_probs = get_predictions(model, test_loader, device)
    report = compute_classification_report(y_true, y_pred, y_probs, class_names)
    print_report(report)

    os.makedirs(args.out_dir, exist_ok=True)
    serializable = {k: v for k, v in report.items() if k not in ("confusion_matrix", "class_names")}
    serializable["confusion_matrix"] = report["confusion_matrix"].tolist()
    serializable["class_names"] = report["class_names"]
    with open(os.path.join(args.out_dir, "classification_report.json"), "w") as f:
        json.dump(serializable, f, indent=2)

    os.makedirs(args.fig_dir, exist_ok=True)
    visualize.plot_confusion_matrix(report["confusion_matrix"], class_names, args.fig_dir)
    visualize.plot_roc_curves(y_true, y_probs, class_names, args.fig_dir)
    if history is not None:
        visualize.plot_training_curves(history, args.fig_dir)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data_files")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/resnet18_pet.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--fig-dir", type=str, default="figures")
    args = parser.parse_args()
    run(args)
