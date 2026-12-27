"""Configuration loading. All relative paths resolve against the project root."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATASET_CONFIGS = {
    "allemagne": "config/allemagne.yaml",
    "maroc": "config/maroc.yaml",
}


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def parse_classes(value: Any, valid_ids: list[int] | None = None) -> list[int] | str:
    """Turn "all", "1,2,3" or a list into sorted dataset class ids."""
    if value == "all":
        return sorted(valid_ids) if valid_ids is not None else "all"
    if isinstance(value, str):
        value = value.split(",")
    ids = sorted({int(v) for v in value})
    if len(ids) < 2 or ids[0] < 0:
        raise ValueError(f"classes must contain at least two non-negative ids, got {value}")
    if valid_ids is not None and any(i not in valid_ids for i in ids):
        raise ValueError(f"classes must be selected from {valid_ids}, got {value}")
    return ids


def _class_metadata(dataset: str, processed_dir: str | Path) -> tuple[list[int] | None,
                                                                    list[str] | None]:
    metadata = resolve(processed_dir) / "classes.json"
    if metadata.exists():
        data = json.loads(metadata.read_text(encoding="utf-8"))
        return data["class_ids"], data["class_names"]
    if dataset == "allemagne":
        from src.data.classes import CLASSES
        return list(range(len(CLASSES))), [name for name, _ in CLASSES]
    return None, None


def load_config(path: str | Path | None = None, classes: Any = None,
                dataset: str | None = None) -> dict:
    """Load a dataset config and attach the class metadata available on disk."""
    if dataset is not None:
        if dataset not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset '{dataset}'. Choose from {tuple(DATASET_CONFIGS)}")
        path = path or DATASET_CONFIGS[dataset]
    path = path or "config/config.yaml"
    with open(resolve(path), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["dataset"] = dataset or cfg.get("dataset")
    metadata_dataset = cfg["dataset"] or "allemagne"
    valid_ids, class_names = _class_metadata(metadata_dataset, cfg["data"]["processed_dir"])
    cfg["data"]["class_ids"] = valid_ids
    cfg["data"]["class_names"] = class_names
    cfg["data"]["classes"] = parse_classes(
        classes if classes is not None else cfg["data"]["classes"], valid_ids)
    return cfg


def run_name(cfg: dict) -> str:
    """Folder name separating artifacts by dataset."""
    if cfg.get("dataset"):
        return cfg["dataset"]
    return f"gtsrb{len(cfg['data']['classes'])}"
