"""Manifest -> cached arrays -> DataLoaders."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SignDataset
from src.data.preprocessing import build_augmentation, load_image, resize_image
from src.utils.config import resolve


def load_manifest(cfg: dict) -> pd.DataFrame:
    path = resolve(cfg["data"]["processed_dir"]) / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m src.data.prepare")
    return pd.read_csv(path, keep_default_na=False)


def load_split(cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """(images N x 3 x S x S uint8, labels 0..K-1) for one split, cached on disk."""
    classes, size = cfg["data"]["classes"], cfg["data"]["image_size"]
    manifest = load_manifest(cfg)
    source_split = "validation" if split == "val" and cfg.get("dataset") == "maroc" else split
    rows = manifest[(manifest.split == source_split) & manifest.class_id.isin(classes)]
    key = hashlib.sha1(rows[["path", "class_id"]].to_csv(index=False).encode()).hexdigest()[:10]
    cache = resolve(cfg["data"]["processed_dir"]) / f"cache_{split}_{size}_{key}.npz"
    if cache.exists():
        with np.load(cache) as data:
            return data["images"], data["labels"]
    images = np.empty((len(rows), 3, size, size), dtype=np.uint8)
    for i, path in enumerate(rows.path):
        images[i] = resize_image(load_image(resolve(path)), size).numpy()
    to_label = {c: i for i, c in enumerate(classes)}
    labels = np.array([to_label[c] for c in rows.class_id], dtype=np.int64)
    np.savez(cache, images=images, labels=labels)
    return images, labels


def make_loader(cfg: dict, split: str) -> DataLoader:
    images, labels = load_split(cfg, split)
    train = split == "train"
    a, data = cfg["augmentation"], cfg["data"]
    # The dataset works with 0..K-1 labels, so translate the flip-safe GTSRB ids.
    safe = {i for i, c in enumerate(data["classes"]) if c in a["flip_safe_classes"]}
    dataset = SignDataset(
        images, labels, data["normalize"]["mean"], data["normalize"]["std"],
        augment=build_augmentation(cfg) if train else None,
        flip_probability=a["horizontal_flip_probability"], flip_safe=safe,
    )
    return DataLoader(
        dataset, batch_size=cfg["training"]["batch_size"], shuffle=train,
        num_workers=cfg["training"]["num_workers"], pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
