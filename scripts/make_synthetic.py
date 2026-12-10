"""Genera datasets SINTÉTICOS con la misma estructura de HAM10000 y ChestX-ray14 para
probar el pipeline sin descargar nada. La clase está codificada en una mancha cuya
posición es aleatoria, así que un Grad-CAM correcto debe apuntar a la mancha
(se guardan máscaras para el pointing game).

    python scripts/make_synthetic.py --out data/synth --n 600
"""
from PIL import Image, ImageDraw, ImageFilter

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


