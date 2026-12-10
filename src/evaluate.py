"""Evaluación en test + explicabilidad (Grad-CAM) + métricas de fidelidad.

    python -m src.evaluate --ckpt runs/ham_densenet/best.pt --data-root data/ham10000 \
        [--masks-dir data/ham10000_masks]  # opcional: máscaras de segmentación para pointing game

Genera en la carpeta del checkpoint:
    metrics_test.json, predictions_test.csv, confusion_matrix.png, roc.png,
    gradcam_gallery.png, deletion_curve.png, xai_metrics.json
"""
from __future__ import annotations

import argparse


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-root", default=None, help="si cambió de ruta respecto al entrenamiento")
    p.add_argument("--masks-dir", default=None)
    p.add_argument("--n-gallery", type=int, default=12)
    p.add_argument("--n-xai", type=int, default=200, help="imágenes de test para métricas XAI")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args(argv)


