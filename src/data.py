"""Carga de datos para HAM10000 (ISIC 2018 Task 3) y NIH ChestX-ray14.

Puntos metodológicos clave:
- HAM10000 tiene varias imágenes de la MISMA lesión. Se divide por `lesion_id`
  para evitar fuga de información (data leakage) entre train/val/test.
- ChestX-ray14 tiene varias radiografías del MISMO paciente. Se usa el split
  oficial (train_val_list.txt / test_list.txt), que ya está separado por paciente,
  y la validación se saca de train_val agrupando por `Patient ID`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
HAM_NAMES = {
    "akiec": "Queratosis actínica / Bowen",
    "bcc": "Carcinoma basocelular",
    "bkl": "Lesión queratósica benigna",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Nevo melanocítico",
    "vasc": "Lesión vascular",
}
CXR_CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]


@dataclass
class DatasetSpec:
    name: str
    classes: list[str]
    multilabel: bool  # True: sigmoid + BCE (CXR). False: softmax + CE (HAM)


SPECS = {
    "ham10000": DatasetSpec("ham10000", HAM_CLASSES, multilabel=False),
    "chestxray14": DatasetSpec("chestxray14", CXR_CLASSES, multilabel=True),
}


def index_images(root: str | Path, exts=(".jpg", ".jpeg", ".png")) -> dict[str, str]:
    """Mapa nombre_de_archivo(sin extensión y con extensión) -> ruta, buscando recursivamente.
    Así no importa cómo descomprimiste las carpetas (part_1/part_2, images_001...)."""
    idx = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(exts):
                p = os.path.join(dirpath, f)
                idx[f] = p
                idx[os.path.splitext(f)[0]] = p
    return idx


