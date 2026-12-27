"""Download a dataset into data/raw.

    python -m src.data.download                  # official archives
    python -m src.data.download --source github  # mirror (needs git)
"""
from __future__ import annotations

import argparse
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from src.utils.config import load_config, resolve

BASE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
ARCHIVES = [
    "GTSRB_Final_Training_Images.zip",
    "GTSRB_Final_Test_Images.zip",
    "GTSRB_Final_Test_GT.zip",
]
MIRROR = "https://github.com/alexlevankou/GTSRB.git"
HF_BASE = ("https://huggingface.co/datasets/afyfbadreddine77/"
           "moroccan-traffic-signs/resolve/main/data/")
MOROC_FILES = [
    *(f"train-{i:05d}-of-00015.parquet" for i in range(15)),
    "validation-00000-of-00002.parquet",
    "validation-00001-of-00002.parquet",
    "test-00000-of-00002.parquet",
    "test-00001-of-00002.parquet",
]


def safe_extract(archive: Path, target: Path) -> None:
    """Extract a zip, refusing entries that escape the target folder."""
    root = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise ValueError(f"Unsafe path in archive: {name}")
        zf.extractall(root)


def download_official(raw: Path) -> None:
    for name in ARCHIVES:
        dest = raw / name
        if not dest.exists():
            print(f"Downloading {name} ...")
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(BASE + name, tmp)
            tmp.rename(dest)
        print(f"Extracting {name} ...")
        safe_extract(dest, raw)


def download_maroc(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name in MOROC_FILES:
        dest = raw / name
        if dest.exists():
            print(f"Already downloaded {name}")
            continue
        print(f"Downloading {name} ...")
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(HF_BASE + name, tmp)
        tmp.replace(dest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["official", "github"], default="official")
    parser.add_argument("--dataset", choices=("allemagne", "maroc"), default="allemagne")
    args = parser.parse_args(argv)
    raw = resolve(load_config(dataset=args.dataset)["data"]["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    if args.dataset == "maroc":
        download_maroc(raw)
    elif args.source == "official":
        download_official(raw)
    elif not (raw / "mirror").exists():
        subprocess.run(["git", "clone", "--depth", "1", MIRROR, str(raw / "mirror")], check=True)
    print(f"Done. Now run: python -m src.data.prepare --dataset {args.dataset}")


if __name__ == "__main__":
    main()
