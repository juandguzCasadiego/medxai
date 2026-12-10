"""Genera datasets SINTÉTICOS con la misma estructura de HAM10000 y ChestX-ray14 para
probar el pipeline sin descargar nada. La clase está codificada en una mancha cuya
posición es aleatoria, así que un Grad-CAM correcto debe apuntar a la mancha
(se guardan máscaras para el pointing game).

    python scripts/make_synthetic.py --out data/synth --n 600
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

HAM = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CXR = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
       "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
COLORS = [(120, 40, 40), (40, 40, 120), (40, 110, 40), (130, 110, 30), (20, 20, 20), (110, 50, 110), (180, 30, 60)]


def blob(img, mask, k, rng, S):
    r = rng.integers(S // 10, S // 6)
    cx, cy = rng.integers(r, S - r, size=2)
    d, dm = ImageDraw.Draw(img), ImageDraw.Draw(mask)
    box = [cx - r, cy - r, cx + r, cy + r]
    if k % 3 == 0:
        d.ellipse(box, fill=COLORS[k % 7]); dm.ellipse(box, fill=255)
    elif k % 3 == 1:
        d.rectangle(box, fill=COLORS[k % 7]); dm.rectangle(box, fill=255)
    else:
        tri = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
        d.polygon(tri, fill=COLORS[k % 7]); dm.polygon(tri, fill=255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth"); ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--size", type=int, default=96)
    a = ap.parse_args(); rng = np.random.default_rng(0); S = a.size

    # ---- HAM10000-like ----
    root = Path(a.out) / "ham10000"; (root / "HAM10000_images_part_1").mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "ham10000_masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(a.n):
        k = int(rng.choice(7, p=[.05, .07, .12, .03, .12, .55, .06]))
        lesion = f"HAM_{i // 2:07d}" if i % 2 else f"HAM_{i // 2:07d}"
        k = rows[-1]["k"] if i % 2 and rows else k  # 2 imágenes por lesión, misma clase
        img = Image.new("RGB", (S, S), tuple(int(v) for v in rng.integers(170, 220, 3)))
        mask = Image.new("L", (S, S), 0)
        blob(img, mask, k, rng, S)
        img = img.filter(ImageFilter.GaussianBlur(1))
        arr = np.clip(np.array(img, dtype=np.int16) + rng.integers(-15, 15, (S, S, 3)), 0, 255).astype(np.uint8)
        iid = f"ISIC_{i:07d}"
        Image.fromarray(arr).save(root / "HAM10000_images_part_1" / f"{iid}.jpg")
        mask.save(Path(a.out) / "ham10000_masks" / f"{iid}_segmentation.png")
        rows.append({"lesion_id": lesion, "image_id": iid, "dx": HAM[k], "k": k})
    pd.DataFrame(rows).drop(columns="k").to_csv(root / "HAM10000_metadata.csv", index=False)

    # ---- ChestX-ray14-like ----
    root = Path(a.out) / "chestxray14"; (root / "images_001" / "images").mkdir(parents=True, exist_ok=True)
    rows, test = [], []
    for i in range(a.n):
        pid = i // 3
        img = Image.new("RGB", (S, S), (60, 60, 60)); mask = Image.new("L", (S, S), 0)
        labs = [CXR[j] for j in range(14) if rng.random() < 0.08]
        for lab in labs[:2]:
            blob(img, mask, CXR.index(lab), rng, S)
        name = f"{i:08d}_000.png"
        img.convert("L").save(root / "images_001" / "images" / name)
        rows.append({"Image Index": name, "Finding Labels": "|".join(labs) or "No Finding", "Patient ID": pid})
        if pid % 5 == 0:
            test.append(name)
    pd.DataFrame(rows).to_csv(root / "Data_Entry_2017.csv", index=False)
    (root / "test_list.txt").write_text("\n".join(test))
    (root / "train_val_list.txt").write_text("\n".join(r["Image Index"] for r in rows if r["Image Index"] not in set(test)))
    print("listo en", a.out)


if __name__ == "__main__":
    main()
