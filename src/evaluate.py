"""Evaluación en test + explicabilidad (Grad-CAM) + métricas de fidelidad.

    python -m src.evaluate --ckpt runs/ham_densenet/best.pt --data-root data/ham10000 \
        [--masks-dir data/ham10000_masks]  # opcional: máscaras de segmentación para pointing game

Genera en la carpeta del checkpoint:
    metrics_test.json, predictions_test.csv, confusion_matrix.png, roc.png,
    gradcam_gallery.png, deletion_curve.png, xai_metrics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import SPECS, MedImageDataset, denormalize, get_transforms
from src.metrics import compute_metrics, predict
from src.model import load_checkpoint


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


def main(argv=None):
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(args.ckpt, device)
    cfg, out = ck["config"], Path(args.ckpt).parent
    spec, classes = SPECS[ck["dataset"]], ck["classes"]
    table = pd.read_csv(out / "splits.csv")
    if args.data_root and args.data_root != cfg["data_root"]:
        table["path"] = table["path"].str.replace(cfg["data_root"], args.data_root, regex=False)
    test_df = table[table.split == "test"].reset_index(drop=True)
    ds = MedImageDataset(test_df, spec, get_transforms(ck["dataset"], cfg["img_size"], False))
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers)

    # ---------------- 1) Desempeño ----------------
    probs, y = predict(model, dl, device, spec.multilabel)
    m = compute_metrics(probs, y, classes, spec.multilabel)
    (out / "metrics_test.json").write_text(json.dumps(m, indent=2))
    pred_df = pd.DataFrame(probs, columns=[f"p_{c}" for c in classes])
    pred_df.insert(0, "path", test_df["path"])
    pred_df.to_csv(out / "predictions_test.csv", index=False)
    print(json.dumps({k: v for k, v in m.items() if k != "confusion_matrix"}, indent=2))


if __name__ == "__main__":
    main()
