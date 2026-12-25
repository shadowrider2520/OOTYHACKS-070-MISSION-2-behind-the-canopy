"""Shared helpers: devices, image IO, manifests, splits, datasets."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(pref: str = "auto") -> str:
    import torch

    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_rgb(path: str | os.PathLike) -> Image.Image:
    img = Image.open(path)
    img.load()
    return img.convert("RGB")


def list_images(root: str | os.PathLike) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


def read_images_with_labels(root: str | os.PathLike, labelled: bool = True) -> pd.DataFrame:
    """Folder layout `root/<species>/<img>.jpg` -> DataFrame(path, label).

    With labelled=False every image gets label "" (unlabelled field data).
    """
    root = Path(root)
    rows = []
    for p in list_images(root):
        label = ""
        if labelled:
            rel = p.relative_to(root)
            label = rel.parts[0] if len(rel.parts) > 1 else ""
        rows.append({"path": str(p), "label": label})
    return pd.DataFrame(rows, columns=["path", "label"])


def save_json(obj, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: str | os.PathLike):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------

def make_split(
    manifest: pd.DataFrame,
    holdout_classes: list[str] | None = None,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    min_per_class: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Add a `split` column: train / val / test / unknown_test.

    * `holdout_classes` are removed from training entirely and land in
      `unknown_test`. This simulates "species the model has never seen", which
      is how we measure open-set recognition (layer 4) honestly.
    * Classes with fewer than `min_per_class` crops also become unknown_test.
    * Split is grouped by sequence / source image so near-duplicates never leak
      between train and test.
    """
    rng = np.random.default_rng(seed)
    df = manifest.copy()
    holdout = set(holdout_classes or [])
    counts = df["label"].value_counts()
    rare = set(counts[counts < min_per_class].index)
    df["split"] = ""
    # group = camera sequence when known (burst frames are near-duplicates and must
    # not straddle train/test), else the source photo, else the crop itself
    group_col = next(c for c in ("group", "source_image", "path") if c in df.columns)

    unknown_mask = df["label"].isin(holdout | rare) | (df["label"] == "")
    df.loc[unknown_mask, "split"] = "unknown_test"

    for label, sub in df[~unknown_mask].groupby("label"):
        groups = sub[group_col].unique()
        rng.shuffle(groups)
        n = len(groups)
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        if n - n_test - n_val < 1:
            n_test, n_val = max(0, n - 2), 1
        test_g = set(groups[:n_test])
        val_g = set(groups[n_test : n_test + n_val])
        for idx, g in zip(sub.index, sub[group_col]):
            df.at[idx, "split"] = "test" if g in test_g else "val" if g in val_g else "train"
    return df


# ----------------------------------------------------------------------------
# Torch dataset
# ----------------------------------------------------------------------------

class CropDataset:
    """Minimal torch Dataset over a DataFrame with `path` (+ optional label)."""

    def __init__(self, df: pd.DataFrame, transform, class_to_idx: dict[str, int] | None = None):
        self.paths = df["path"].tolist()
        labels = df["label"].fillna("").tolist() if "label" in df.columns else [""] * len(df)
        self.labels = [class_to_idx.get(l, -1) if class_to_idx else -1 for l in labels]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_rgb(self.paths[i])
        return self.transform(img), self.labels[i], i


def make_loader(df, transform, class_to_idx=None, batch_size=32, shuffle=False, num_workers=2, sampler=None):
    from torch.utils.data import DataLoader

    ds = CropDataset(df, transform, class_to_idx)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )
