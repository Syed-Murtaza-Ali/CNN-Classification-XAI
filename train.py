"""
Fine-tune ResNet-18 on Oxford-IIIT Pet.

Usage:
    python train.py --epochs 20 --lr 1e-4 --batch-size 32 --out checkpoints/resnet18_pet.pt
"""

import argparse
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import get_datasets, SEED
from resnet import build_model


def set_global_seed(seed=SEED):
    """Seeds everything that affects run-to-run reproducibility of TRAINING
    itself (new fc-layer init, optimizer/AdamW internals, DataLoader
    shuffling order). This is separate from -- and in addition to -- the
    self-contained RNGs already used for the train/val split and the fixed
    XAI-eval subset in data/dataset.py, which don't touch global state.
    Reuses the same SEED constant as data/dataset.py so the whole pipeline
    is seeded consistently from one source of truth.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def train(args):
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds, val_ds, test_ds, class_names = get_datasets(root=args.data_root)
    # generator ties DataLoader shuffling to the same seed so batch order is
    # reproducible run-to-run, not just the split/subset selection.
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=4, generator=g)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = build_model(num_classes=len(class_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    best_state = None
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

        scheduler.step()
        train_loss, train_acc = running_loss / total, correct / total
        val_loss, val_acc = evaluate(model, val_loader, device, criterion)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch+1}/{args.epochs} "
              f"| train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"| {time.time()-t0:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "best_val_acc": best_val_acc,
        "history": history,
    }, args.out)
    print(f"Saved best checkpoint (val_acc={best_val_acc:.4f}) to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data_files",
                         help="Where the Oxford-IIIT Pet dataset files (images + trimaps) "
                              "get downloaded/cached.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=str, default="checkpoints/resnet18_pet.pt")
    parser.add_argument("--seed", type=int, default=SEED,
                         help="Global seed for model init, optimizer, and DataLoader "
                              "shuffling. Defaults to the same SEED used for the "
                              "train/val split and XAI-eval subset in data/dataset.py.")
    args = parser.parse_args()

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    train(args)
