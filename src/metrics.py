from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score,
                             accuracy_score, confusion_matrix)


@torch.no_grad()
def predict(model, loader, device, multilabel: bool):
    """Devuelve (probabilidades N×K, targets) para todo el loader."""
    model.eval()
    P, Y = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True)).float()
        P.append((torch.sigmoid(logits) if multilabel else logits.softmax(1)).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def _safe_auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")


def compute_metrics(probs: np.ndarray, y: np.ndarray, classes: list[str], multilabel: bool) -> dict:
    K = len(classes)
    if multilabel:
        per_auc = {c: _safe_auc(y[:, k], probs[:, k]) for k, c in enumerate(classes)}
        return {"macro_auc": float(np.nanmean(list(per_auc.values()))), "per_class_auc": per_auc}
    pred = probs.argmax(1)
    onehot = np.eye(K)[y]
    per_auc = {c: _safe_auc(onehot[:, k], probs[:, k]) for k, c in enumerate(classes)}
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "macro_auc": float(np.nanmean(list(per_auc.values()))),
        "per_class_auc": per_auc,
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(K))).tolist(),
    }
