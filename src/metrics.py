from __future__ import annotations

import numpy as np
import torch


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

