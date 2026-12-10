"""Entrenamiento por transfer learning.

Ejemplo (Colab, GPU T4):
    python -m src.train --dataset ham10000 --data-root data/ham10000 \
        --arch densenet121 --epochs 25 --out runs/ham_densenet
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import SPECS, MedImageDataset, build_table, class_weights, get_transforms
from src.metrics import compute_metrics, predict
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


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = SPECS[args.dataset]

    table = build_table(args.dataset, args.data_root, args.seed)
    table.to_csv(out / "splits.csv", index=False)
    tr_df = table[table.split == "train"]
    if args.max_train and len(tr_df) > args.max_train:
        tr_df = tr_df.sample(args.max_train, random_state=args.seed)
    print({s: int((table.split == s).sum()) for s in ["train", "val", "test"]}, "| train usado:", len(tr_df))

    ds_tr = MedImageDataset(tr_df, spec, get_transforms(args.dataset, args.img_size, True))
    ds_va = MedImageDataset(table[table.split == "val"], spec, get_transforms(args.dataset, args.img_size, False))
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device == "cuda")
    dl_tr = DataLoader(ds_tr, shuffle=True, drop_last=len(ds_tr) > args.batch_size, **kw)
    dl_va = DataLoader(ds_va, shuffle=False, **kw)

    model = build_model(args.arch, len(spec.classes), pretrained=not args.no_pretrained).to(device)
    w = None if args.no_class_weights else class_weights(ds_tr).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=w) if spec.multilabel else nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * max(1, len(dl_tr))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Métrica de selección: AUC macro (ambos datasets): robusta al desbalance.
    best, bad, hist = -1.0, 0, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(x); n += len(x)
        probs, yv = predict(model, dl_va, device, spec.multilabel)
        m = compute_metrics(probs, yv, spec.classes, spec.multilabel)
        row = {"epoch": ep, "train_loss": tot / max(n, 1), "val_macro_auc": m["macro_auc"],
               "val_bal_acc": m.get("balanced_accuracy", float("nan")), "sec": time.time() - t0}
        hist.append(row); print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}))
        if m["macro_auc"] > best:
            best, bad = m["macro_auc"], 0
            torch.save({"state_dict": model.state_dict(), "config": vars(args),
                        "classes": spec.classes, "dataset": args.dataset, "epoch": ep,
                        "val_metrics": m}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping en época {ep}"); break
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    print(f"Mejor AUC macro en validación: {best:.4f} -> {out/'best.pt'}")


if __name__ == "__main__":
    main()
