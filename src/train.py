"""Entrenamiento por transfer learning.

Ejemplo (Colab, GPU T4):
    python -m src.train --dataset ham10000 --data-root data/ham10000 \
        --arch densenet121 --epochs 25 --out runs/ham_densenet
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from src.data import SPECS, MedImageDataset, build_table, class_weights, get_transforms
from src.model import ARCHS, build_model


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(SPECS), default="ham10000")
    p.add_argument("--data-root", required=True)
    p.add_argument("--arch", choices=ARCHS, default="densenet121")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=6, help="early stopping (épocas sin mejorar)")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--max-train", type=int, default=0, help="submuestrear train (0 = todo)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs/exp")
    return p.parse_args(argv)


def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


