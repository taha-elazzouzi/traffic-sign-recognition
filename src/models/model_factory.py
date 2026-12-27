"""Common construction / checkpoint interface for all models."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from src.data.classes import CLASSES
from src.models.cnn import TrafficSignCNN
from src.models.mobilenet import MobileNetV3Transfer
from src.utils.config import resolve

MODEL_NAMES = ("cnn", "mobilenet_v3")
DISPLAY_NAMES = {
    "best": "Best validation model",
    "cnn": "Custom CNN",
    "mobilenet_v3": "MobileNetV3-Small",
}


def model_kwargs(cfg: dict, name: str) -> dict:
    """Constructor arguments taken from the configuration."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
    section = dict(cfg["models"][name])
    section.pop("learning_rate", None)
    section.pop("freeze_epochs", None)
    if name == "cnn":
        section["image_size"] = cfg["data"]["image_size"]
    elif section.get("pretrained_weights"):
        section["pretrained_weights"] = str(resolve(section["pretrained_weights"]))
    return section


def create_model(name: str, num_classes: int, kwargs: dict) -> nn.Module:
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
    cls = {"cnn": TrafficSignCNN, "mobilenet_v3": MobileNetV3Transfer}[name]
    return cls(num_classes=num_classes, **kwargs)


def save_checkpoint(path: Path, model: nn.Module, name: str, kwargs: dict, cfg: dict,
                    extra: dict | None = None) -> None:
    """Self-describing checkpoint: everything needed to rebuild and preprocess."""
    stored = dict(kwargs)
    if name == "mobilenet_v3":
        stored.update(pretrained=False, pretrained_weights=None,
                      se_before_activation=model.se_before_activation)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    class_ids = cfg["data"]["classes"]
    all_ids = cfg["data"].get("class_ids") or list(range(len(CLASSES)))
    all_names = cfg["data"].get("class_names") or [item[0] for item in CLASSES]
    all_descriptions = cfg["data"].get("class_descriptions")
    if all_descriptions is None:
        all_descriptions = ([item[1] for item in CLASSES]
                            if (cfg.get("dataset") or "allemagne") == "allemagne"
                            else [""] * len(all_names))
    name_map = dict(zip(all_ids, all_names))
    description_map = dict(zip(all_ids, all_descriptions))
    class_names = [name_map[i] for i in class_ids]
    class_descriptions = [description_map[i] for i in class_ids]
    torch.save({
        "model_name": name,
        "model_kwargs": stored,
        "dataset": cfg.get("dataset"),
        "class_ids": class_ids,
        "class_names": class_names,
        "class_descriptions": class_descriptions,
        "image_size": cfg["data"]["image_size"],
        "mean": cfg["data"]["normalize"]["mean"],
        "std": cfg["data"]["normalize"]["std"],
        "state_dict": model.state_dict(),
        **(extra or {}),
    }, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No trained model at {path}. Train it first.")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = create_model(ckpt["model_name"], len(ckpt["class_ids"]), ckpt["model_kwargs"])
        model.load_state_dict(ckpt["state_dict"])
    except Exception as exc:  # corrupted files raise many different types
        raise ValueError(f"Invalid or incompatible checkpoint {path}: {exc}") from exc
    return model.to(device).eval(), ckpt
