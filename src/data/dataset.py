"""Reading the official GTSRB layout, leakage-free splitting and the Dataset class."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import normalize

COLUMNS = ["path", "class_id", "track", "width", "height", "split"]


def find_layout(raw_dir: Path) -> tuple[Path, Path, Path]:
    """Locate (training images dir, test images dir, test ground-truth csv)."""
    train = next((p for p in sorted(raw_dir.rglob("Final_Training/Images")) if p.is_dir()), None)
    test = next((p for p in sorted(raw_dir.rglob("Final_Test/Images")) if p.is_dir()), None)
    truth = None
    for csv in sorted(raw_dir.rglob("GT-final_test*.csv")):
        # The image archive ships a label-free copy; we need the one with ClassId.
        if "ClassId" in csv.read_text(encoding="utf-8").split("\n", 1)[0]:
            truth = csv
            break
    if train is None or test is None or truth is None:
        raise FileNotFoundError(
            f"GTSRB not found under {raw_dir}. Need Final_Training/Images, "
            "Final_Test/Images and GT-final_test.csv with a ClassId column. "
            "Run: python -m src.data.download"
        )
    return train, test, truth


def read_index(raw_dir: Path) -> pd.DataFrame:
    """One row per image listed in the official annotation files."""
    train_dir, test_dir, truth = find_layout(raw_dir)
    rows = []
    for class_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        ann = pd.read_csv(class_dir / f"GT-{class_dir.name}.csv", sep=";")
        for r in ann.itertuples():
            # Filenames are <track>_<frame>.ppm: frames of one track show the same sign.
            track = f"{r.ClassId:02d}_{r.Filename.split('_')[0]}"
            rows.append((class_dir / r.Filename, r.ClassId, track, r.Width, r.Height, "train"))
    for r in pd.read_csv(truth, sep=";").itertuples():
        rows.append((test_dir / r.Filename, r.ClassId, "", r.Width, r.Height, "test"))
    return pd.DataFrame(rows, columns=COLUMNS)


def split_by_track(index: pd.DataFrame, val_fraction: float, seed: int) -> pd.DataFrame:
    """Stratified (per class) validation split that keeps every track in one split.

    A random per-image split would put near-identical frames of one physical sign
    in both training and validation and inflate the validation accuracy.
    """
    out = index.copy()
    rng = np.random.default_rng(seed)
    for _, group in out[out.split == "train"].groupby("class_id"):
        tracks = np.array(sorted(group.track.unique()))
        if len(tracks) < 2:
            raise ValueError("Each class needs at least two tracks to be split")
        rng.shuffle(tracks)
        n_val = min(max(1, round(len(tracks) * val_fraction)), len(tracks) - 1)
        out.loc[group.index[group.track.isin(tracks[:n_val])], "split"] = "val"
    return out


class SignDataset(Dataset):
    """Cached uint8 images with optional (training-only) augmentation."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, mean, std,
                 augment=None, flip_probability: float = 0.0, flip_safe: set[int] | None = None):
        self.images = torch.from_numpy(images)
        self.labels = torch.from_numpy(labels).long()
        self.mean, self.std = mean, std
        self.augment = augment
        self.flip_probability = flip_probability
        self.flip_safe = flip_safe or set()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x, y = self.images[i], int(self.labels[i])
        if self.augment is not None:
            x = self.augment(x)
            if y in self.flip_safe and torch.rand(1).item() < self.flip_probability:
                x = x.flip(-1)
        return normalize(x, self.mean, self.std), y
