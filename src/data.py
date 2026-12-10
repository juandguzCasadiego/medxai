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

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from torch.utils.data import Dataset
from torchvision import transforms as T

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


# ----------------------------------------------------------------------------
# Construcción de tablas (una fila por imagen) con columna `split`
# ----------------------------------------------------------------------------

def build_ham10000(root: str, seed: int = 42, val_frac=0.15, test_frac=0.15) -> pd.DataFrame:
    meta = pd.read_csv(Path(root) / "HAM10000_metadata.csv")
    idx = index_images(root)
    meta["path"] = meta["image_id"].map(idx)
    missing = meta["path"].isna().sum()
    if missing:
        print(f"[aviso] {missing} imágenes del CSV no se encontraron en disco; se descartan.")
        meta = meta.dropna(subset=["path"])
    meta["label"] = meta["dx"].map({c: i for i, c in enumerate(HAM_CLASSES)})

    # Split estratificado por clase y agrupado por lesión.
    meta = meta.reset_index(drop=True)
    meta["split"] = "train"
    n_test = max(2, round(1 / test_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(meta, meta["label"], groups=meta["lesion_id"]))
    meta.loc[test_idx, "split"] = "test"

    rest = meta[meta.split == "train"]
    n_val = max(2, round((1 - test_frac) / val_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed + 1)
    _, val_rel = next(sgkf.split(rest, rest["label"], groups=rest["lesion_id"]))
    meta.loc[rest.index[val_rel], "split"] = "val"
    _check_no_group_leak(meta, "lesion_id")
    return meta


def build_chestxray14(root: str, seed: int = 42, val_frac=0.1) -> pd.DataFrame:
    root = Path(root)
    df = pd.read_csv(root / "Data_Entry_2017.csv")
    idx = index_images(root)
    df["path"] = df["Image Index"].map(idx)
    missing = df["path"].isna().sum()
    if missing:
        print(f"[aviso] {missing} imágenes del CSV no se encontraron; se descartan "
              "(normal si solo descargaste algunos images_XXX.tar.gz).")
        df = df.dropna(subset=["path"])
    for c in CXR_CLASSES:
        df[c] = df["Finding Labels"].str.split("|").apply(lambda ls, c=c: int(c in ls))

    test_list = set((root / "test_list.txt").read_text().split())
    df["split"] = np.where(df["Image Index"].isin(test_list), "test", "train")
    tr = df[df.split == "train"]
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    _, val_rel = next(gss.split(tr, groups=tr["Patient ID"]))
    df.loc[tr.index[val_rel], "split"] = "val"
    df = df.reset_index(drop=True)
    _check_no_group_leak(df, "Patient ID")
    return df


def _check_no_group_leak(df: pd.DataFrame, group_col: str):
    g = df.groupby(group_col)["split"].nunique()
    assert (g == 1).all(), f"Fuga: hay {group_col} en más de un split"


def build_table(dataset: str, root: str, seed: int = 42) -> pd.DataFrame:
    if dataset == "ham10000":
        return build_ham10000(root, seed)
    if dataset == "chestxray14":
        return build_chestxray14(root, seed)
    raise ValueError(dataset)


# ----------------------------------------------------------------------------
# Transformaciones y Dataset
# ----------------------------------------------------------------------------

def get_transforms(dataset: str, img_size: int, train: bool):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((img_size, img_size))] + norm)
    if dataset == "ham10000":
        # Dermatoscopia: la orientación no tiene significado clínico -> flips y rotaciones libres.
        aug = [
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.RandomRotation(30),
            T.ColorJitter(0.15, 0.15, 0.1, 0.02),
        ]
    else:
        # Radiografía: NO voltear horizontalmente (el corazón está a la izquierda).
        aug = [
            T.Resize((img_size, img_size)),
            T.RandomAffine(degrees=7, translate=(0.04, 0.04), scale=(0.95, 1.05)),
            T.ColorJitter(0.1, 0.1),
        ]
    return T.Compose(aug + norm)


class MedImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, spec: DatasetSpec, transform):
        self.df = df.reset_index(drop=True)
        self.spec = spec
        self.transform = transform
        if spec.multilabel:
            self.targets = self.df[spec.classes].values.astype(np.float32)
        else:
            self.targets = self.df["label"].values.astype(np.int64)

    def __len__(self):
        return len(self.df)

    def load_pil(self, i: int) -> Image.Image:
        return Image.open(self.df.loc[i, "path"]).convert("RGB")

    def __getitem__(self, i):
        x = self.transform(self.load_pil(i))
        y = torch.as_tensor(self.targets[i])
        return x, y


def class_weights(ds: MedImageDataset) -> torch.Tensor:
    """Multiclase: pesos inversos a la frecuencia (normalizados a media 1).
    Multilabel: pos_weight = negativos / positivos por clase."""
    t = ds.targets
    if ds.spec.multilabel:
        pos = t.sum(0).clip(min=1)
        return torch.tensor((len(t) - pos) / pos, dtype=torch.float32)
    counts = np.bincount(t, minlength=len(ds.spec.classes)).clip(min=1)
    w = len(t) / (len(counts) * counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def denormalize(x: torch.Tensor) -> np.ndarray:
    """Tensor normalizado (3,H,W) -> imagen float [0,1] (H,W,3) para graficar."""
    m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
