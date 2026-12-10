"""Grad-CAM (Selvaraju et al., ICCV 2017) implementado desde cero + métricas de fidelidad.

Grad-CAM para la clase c sobre activaciones A^k (C×h×w) de la última capa convolucional:
    alpha_k^c = (1/hw) * sum_ij  d y^c / d A^k_ij          (importancia del canal k)
    L^c       = ReLU( sum_k alpha_k^c * A^k )               (mapa h×w, se reescala a H×W)
"""
from __future__ import annotations

import numpy as np
import torch


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module | None = None):
        self.model = model.eval()
        layer = target_layer if target_layer is not None else model.backbone
        self._acts = self._grads = None
        self._h = layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self._acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grads", g))

    def remove(self):
        self._h.remove()

