"""Modelos CNN con una interfaz uniforme para Grad-CAM.

Todos exponen:
    model.backbone : imagen -> mapa de activaciones (B, C, h, w)   <- capa objetivo de Grad-CAM
    model.head     : vector (B, C) -> logits (B, K)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

ARCHS = ["densenet121", "resnet50", "resnet18", "efficientnet_b0"]


class MedNet(nn.Module):
    def __init__(self, arch: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        w = "DEFAULT" if pretrained else None
        if arch == "densenet121":
            m = models.densenet121(weights=w)
            # torchvision aplica F.relu(inplace=True) después de `features`; lo hacemos explícito
            # y NO in-place para que los hooks de Grad-CAM vean la activación final limpia.
            self.backbone = nn.Sequential(m.features, nn.ReLU(inplace=False))
            feat_dim = m.classifier.in_features
        elif arch in ("resnet50", "resnet18"):
            m = getattr(models, arch)(weights=w)
            self.backbone = nn.Sequential(*list(m.children())[:-2])  # hasta layer4
            feat_dim = m.fc.in_features
        elif arch == "efficientnet_b0":
            m = models.efficientnet_b0(weights=w)
            self.backbone = m.features
            feat_dim = m.classifier[1].in_features
        else:
            raise ValueError(f"arch debe ser una de {ARCHS}")
        self.arch = arch
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(feat_dim, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.backbone(x)))


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> MedNet:
    return MedNet(arch, num_classes, pretrained)


def load_checkpoint(path: str, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
