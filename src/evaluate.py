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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

from src.data import SPECS, MedImageDataset, denormalize, get_transforms
from src.gradcam import (GradCAM, deletion_curve, energy_in_mask, overlay, pointing_game,
                         randomization_sanity_check)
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
    plot_roc(probs, y, classes, spec.multilabel, out / "roc.png")
    if not spec.multilabel:
        plot_cm(np.array(m["confusion_matrix"]), classes, out / "confusion_matrix.png")

    # ---------------- 2) Galería Grad-CAM ----------------
    cam = GradCAM(model)
    rng = np.random.default_rng(0)
    if spec.multilabel:
        # imágenes con al menos un hallazgo; se explica la clase positiva con mayor probabilidad
        cand = np.where(y.sum(1) > 0)[0]
        idx = rng.choice(cand, min(args.n_gallery, len(cand)), replace=False)
        targets = [int(np.argmax(np.where(y[i] > 0, probs[i], -1))) for i in idx]
    else:
        # mitad aciertos, mitad errores, priorizando clases minoritarias
        pred = probs.argmax(1)
        ok, bad = np.where(pred == y)[0], np.where(pred != y)[0]
        n_bad = min(len(bad), args.n_gallery // 2)
        idx = np.concatenate([rng.choice(ok, min(len(ok), args.n_gallery - n_bad), replace=False),
                              rng.choice(bad, n_bad, replace=False)]).astype(int)
        targets = [int(pred[i]) for i in idx]  # se explica la clase PREDICHA
    plot_gallery(model, cam, ds, idx, targets, probs, y, classes, spec.multilabel, device,
                 out / "gradcam_gallery.png")

    # ---------------- 3) Métricas de fidelidad ----------------
    n = min(args.n_xai, len(ds))
    sub = rng.choice(len(ds), n, replace=False)
    auc_cam, auc_rnd, rhos, pg, en = [], [], [], [], []
    curves_c, curves_r = [], []
    for i in sub:
        x = ds[i][0][None].to(device)
        t = int(np.argmax(probs[i]))
        c, _, _ = cam(x, t)
        f, pc, a1 = deletion_curve(model, x, c[0], t, spec.multilabel)
        _, pr, a2 = deletion_curve(model, x, None, t, spec.multilabel, rng=rng)
        auc_cam.append(a1); auc_rnd.append(a2); curves_c.append(pc); curves_r.append(pr)
        if len(rhos) < 50:
            rhos.append(randomization_sanity_check(model, x, t))
        if args.masks_dir:
            mpath = find_mask(args.masks_dir, test_df.loc[i, "path"])
            if mpath:
                mk = np.array(Image.open(mpath).convert("L").resize(c[0].shape[::-1], Image.NEAREST))
                pg.append(pointing_game(c[0], mk)); en.append(energy_in_mask(c[0], mk))
    xai = {
        "n_images": int(n),
        "deletion_auc_gradcam_mean": float(np.mean(auc_cam)),
        "deletion_auc_random_mean": float(np.mean(auc_rnd)),
        "deletion_gradcam_better_than_random_frac": float(np.mean(np.array(auc_cam) < np.array(auc_rnd))),
        "randomization_spearman_mean": float(np.nanmean(rhos)),
    }
    if pg:
        xai.update({"pointing_game_acc": float(np.mean(pg)), "energy_in_mask_mean": float(np.mean(en)),
                    "n_with_mask": len(pg)})
    (out / "xai_metrics.json").write_text(json.dumps(xai, indent=2))
    print(json.dumps(xai, indent=2))
    plot_deletion(f, np.array(curves_c), np.array(curves_r), out / "deletion_curve.png")
    cam.remove()


# ----------------------------------------------------------------------------
def find_mask(masks_dir, img_path):
    stem = Path(img_path).stem
    for pat in (f"{stem}_segmentation.png", f"{stem}.png", f"{stem}_mask.png"):
        p = Path(masks_dir) / pat
        if p.exists():
            return p
    return None


def plot_gallery(model, cam, ds, idx, targets, probs, y, classes, multilabel, device, path):
    cols = 4
    rows = max(1, int(np.ceil(len(idx) / cols)))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 4.2, rows * 2.4))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for j, (i, t) in enumerate(zip(idx, targets)):
        x = ds[int(i)][0][None].to(device)
        c, _, _ = cam(x, t)
        img = denormalize(x[0])
        r, cc = divmod(j, cols)
        a0, a1 = axes[r, 2 * cc], axes[r, 2 * cc + 1]
        a0.imshow(img); a1.imshow(overlay(img, c[0]))
        if multilabel:
            true = ", ".join(cl for k, cl in enumerate(classes) if y[i][k] > 0)
            a0.set_title(f"Real: {true}"[:38], fontsize=7)
            a1.set_title(f"CAM {classes[t]} p={probs[i][t]:.2f}", fontsize=7)
        else:
            ok = "✓" if t == y[i] else "✗"
            a0.set_title(f"Real: {classes[y[i]]}", fontsize=8)
            a1.set_title(f"{ok} Pred: {classes[t]} p={probs[i][t]:.2f}", fontsize=8,
                         color="green" if t == y[i] else "red")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_roc(probs, y, classes, multilabel, path):
    K = len(classes)
    Y = y if multilabel else np.eye(K)[y]
    plt.figure(figsize=(5, 5))
    for k in range(K):
        if len(np.unique(Y[:, k])) == 2:
            fpr, tpr, _ = roc_curve(Y[:, k], probs[:, k])
            plt.plot(fpr, tpr, lw=1.2, label=classes[k])
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("Tasa de falsos positivos"); plt.ylabel("Sensibilidad")
    plt.legend(fontsize=6, ncol=2); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_cm(cm, classes, path):
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    plt.figure(figsize=(5, 4.5))
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if cmn[i, j] > 0.5 else "black")
    plt.xticks(range(len(classes)), classes, rotation=45); plt.yticks(range(len(classes)), classes)
    plt.xlabel("Predicha"); plt.ylabel("Real"); plt.colorbar(fraction=0.046)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_deletion(f, cc, cr, path):
    plt.figure(figsize=(4.5, 3.5))
    for curves, lab in ((cc, "Grad-CAM"), (cr, "Aleatorio")):
        mu, sd = curves.mean(0), curves.std(0)
        plt.plot(f, mu, label=f"{lab} (AUC={np.trapezoid(mu, f) if hasattr(np,'trapezoid') else np.trapz(mu,f):.3f})")
        plt.fill_between(f, mu - sd, mu + sd, alpha=0.15)
    plt.xlabel("Fracción de píxeles borrados"); plt.ylabel("Probabilidad de la clase")
    plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


if __name__ == "__main__":
    main()
