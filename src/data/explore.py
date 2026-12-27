"""Inspect a prepared dataset by split and class."""
from __future__ import annotations

import argparse

import pandas as pd

from src.data.data_loader import load_manifest
from src.utils.config import load_config, resolve


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("allemagne", "maroc"), default="allemagne")
    args = parser.parse_args(argv)
    cfg = load_config(dataset=args.dataset)
    manifest = load_manifest(cfg)
    classes = cfg["data"]["classes"]
    if classes == "all":
        raise SystemExit("Run the preparation command before exploration.")
    manifest = manifest[manifest.class_id.isin(classes)]
    names = cfg["data"]["class_names"]
    ids = cfg["data"]["class_ids"]
    name_map = dict(zip(ids, names))
    manifest["class_name"] = manifest.class_id.map(name_map)
    print(f"Dataset: {args.dataset}")
    print(f"Rows: {len(manifest)}")
    print("\nSplit counts")
    print(manifest.split.value_counts().to_string())
    print("\nClass counts")
    print(manifest.groupby(["class_name", "split"]).size().unstack(fill_value=0).to_string())
    rare = resolve(cfg["data"]["processed_dir"]) / "rare_classes.csv"
    if rare.exists():
        print("\nRare classes excluded")
        print(pd.read_csv(rare).to_string(index=False))


if __name__ == "__main__":
    main()
