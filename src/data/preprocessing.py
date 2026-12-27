"""Image loading, resizing, normalisation and augmentation.

Validation, test and inference all go through `load_image` -> `resize_image`
-> `normalize`, so the model always sees identically prepared inputs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.transforms import v2


class InvalidImageError(ValueError):
    """The input cannot be read as an image."""


def load_image(source: str | Path | Image.Image) -> Image.Image:
    """Read a path, file object or PIL image and return an upright RGB image."""
    try:
        if isinstance(source, Image.Image):
            img = source
        else:
            img = Image.open(source)
            img.load()
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            img = Image.alpha_composite(background, rgba)
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
            Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"Cannot read this file as an image: {exc}") from exc


def resize_image(img: Image.Image, size: int) -> torch.Tensor:
    """Resize to size x size and return a uint8 CHW tensor."""
    resized = img.resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(resized, dtype=np.uint8)).permute(2, 0, 1)


def normalize(x: torch.Tensor, mean: list[float], std: list[float]) -> torch.Tensor:
    """uint8 CHW tensor -> normalised float tensor."""
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (x.float() / 255.0 - m) / s


def preprocess(source, size: int, mean: list[float], std: list[float]) -> torch.Tensor:
    """Full inference pipeline: returns a 3 x size x size float tensor."""
    return normalize(resize_image(load_image(source), size), mean, std)


def build_augmentation(cfg: dict) -> v2.Transform:
    """Training-only geometric and photometric jitter (no mirroring here)."""
    a = cfg["augmentation"]
    return v2.Compose([
        v2.RandomAffine(
            degrees=a["rotation_degrees"],
            translate=(a["translate"], a["translate"]),
            scale=tuple(a["scale"]),
            interpolation=v2.InterpolationMode.BILINEAR,
        ),
        v2.ColorJitter(brightness=a["brightness"], contrast=a["contrast"]),
    ])
