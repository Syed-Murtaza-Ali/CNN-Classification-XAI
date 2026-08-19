"""
Standard classification evaluation: accuracy, precision/recall/F1 (macro AND
weighted -- both reported, macro treated as the primary number since Oxford-IIIT
Pet is near class-balanced), confusion matrix, and one-vs-rest ROC-AUC.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score, roc_curve
)


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_labels.append(labels.numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (np.concatenate(all_labels), np.concatenate(all_preds),
            np.concatenate(all_probs))


def compute_classification_report(y_true, y_pred, y_probs, class_names):
    acc = accuracy_score(y_true, y_pred)

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_true, y_pred)

    # One-vs-rest ROC-AUC, macro and weighted averaged across classes.
    try:
        roc_auc_macro = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
        roc_auc_weighted = roc_auc_score(y_true, y_probs, multi_class="ovr", average="weighted")
    except ValueError:
        roc_auc_macro, roc_auc_weighted = float("nan"), float("nan")

    return {
        "accuracy": acc,
        "precision_macro": prec_macro, "recall_macro": rec_macro, "f1_macro": f1_macro,
        "precision_weighted": prec_weighted, "recall_weighted": rec_weighted, "f1_weighted": f1_weighted,
        "roc_auc_macro": roc_auc_macro, "roc_auc_weighted": roc_auc_weighted,
        "confusion_matrix": cm,
        "class_names": class_names,
    }


def print_report(report):
    print(f"Accuracy:            {report['accuracy']:.4f}")
    print(f"Precision (macro):   {report['precision_macro']:.4f}   (weighted: {report['precision_weighted']:.4f})")
    print(f"Recall (macro):      {report['recall_macro']:.4f}   (weighted: {report['recall_weighted']:.4f})")
    print(f"F1 (macro):          {report['f1_macro']:.4f}   (weighted: {report['f1_weighted']:.4f})")
    print(f"ROC-AUC (macro):     {report['roc_auc_macro']:.4f}   (weighted: {report['roc_auc_weighted']:.4f})")
