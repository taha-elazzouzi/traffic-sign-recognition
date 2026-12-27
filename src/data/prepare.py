"""Validate every image and write a dataset-specific processed manifest.

    python -m src.data.prepare
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data.dataset import read_index, split_by_track
from src.data.maroc import read_maroc_index
from src.data.preprocessing import InvalidImageError, load_image
from src.utils.config import ROOT, load_config, resolve


def check_images(index: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Drop missing or undecodable files and report them."""
    bad = []
    for i, path in tqdm(index.path.items(), total=len(index), desc="Checking images"):
        if not Path(path).is_file():
            bad.append({"index": i, "path": str(path), "problem": "missing"})
            continue
        try:
            load_image(path)
        except InvalidImageError as exc:
            bad.append({"index": i, "path": str(path), "problem": str(exc)})
    return index.drop(index=[b["index"] for b in bad]), bad


def portable(path) -> str:
    """Project-relative POSIX path when possible."""
    p = Path(path).resolve()
    root = ROOT.resolve()
    return p.relative_to(root).as_posix() if p.is_relative_to(root) else p.as_posix()


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("allemagne", "maroc"), default="allemagne")
    args = parser.parse_args(argv)
    cfg = load_config(dataset=args.dataset)
    data = cfg["data"]
    out = resolve(data["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if args.dataset == "allemagne":
        index, bad = check_images(read_index(resolve(data["raw_dir"])))
        class_names = cfg["data"]["class_names"]
        class_ids = cfg["data"]["class_ids"]
        manifest = split_by_track(index, data["val_fraction"], cfg["seed"])
    else:
        index, class_names, bad = read_maroc_index(
            resolve(data["raw_dir"]), out / "images")
        class_ids = list(range(len(class_names)))
        threshold = data["rare_class_threshold"]
        counts = index.class_id.value_counts().to_dict()
        rare = [{"class_id": i, "class_name": class_names[i],
                 "box_count": counts.get(i, 0), "threshold": threshold}
                for i in class_ids if counts.get(i, 0) < threshold]
        pd.DataFrame(rare, columns=[
            "class_id", "class_name", "box_count", "threshold",
        ]).to_csv(out / "rare_classes.csv", index=False)
        kept = [i for i in class_ids if counts.get(i, 0) >= threshold]
        index = index[index.class_id.isin(kept)]
        class_ids, class_names = kept, [class_names[i] for i in kept]
        manifest = index
        print(f"Excluded {len(rare)} rare classes below {threshold} boxes")
    selected = data["classes"]
    if selected != "all":
        selected_set = set(selected)
        manifest = manifest[manifest.class_id.isin(selected_set)]
        keep = [i for i in class_ids if i in selected_set]
        class_ids, class_names = keep, [class_names[class_ids.index(i)] for i in keep]
    if len(class_ids) < 2:
        raise ValueError("At least two classes are required for training")
    metadata = {"class_ids": class_ids, "class_names": class_names}
    (out / "classes.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    manifest["path"] = manifest.path.map(portable)
    manifest.to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(bad, columns=["index", "path", "problem"]).to_csv(out / "invalid_images.csv", index=False)
    for old in out.glob("cache_*.npz"):
        old.unlink()
    print(manifest.split.value_counts().to_string())
    print(f"Classes: {len(class_ids)}")
    print(f"Invalid or missing images: {len(bad)}")


if __name__ == "__main__":
    main()
