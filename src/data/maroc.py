"""Read the Moroccan detection parquet files and crop every annotated sign."""
from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

COLUMNS = [
    "path", "class_id", "track", "width", "height", "split",
    "source_image_id", "source_hash",
]


def _class_names(raw_dir: Path) -> list[str]:
    files = sorted(raw_dir.glob("train-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Moroccan train parquet files under {raw_dir}")
    schema = pq.read_schema(files[0])
    metadata = schema.metadata
    if metadata is None or b"huggingface" not in metadata:
        raise ValueError(f"Missing Hugging Face class metadata in {files[0]}")
    data = json.loads(metadata[b"huggingface"])
    return data["info"]["features"]["objects"]["category"]["feature"]["names"]


def _split_files(raw_dir: Path, split: str) -> list[Path]:
    files = sorted(raw_dir.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {split} parquet files under {raw_dir}")
    return files


def read_maroc_index(raw_dir: Path, crop_dir: Path) -> tuple[pd.DataFrame, list[str],
                                                            list[dict]]:
    """Crop the annotations and return a classification manifest.

    The source image hash and image id are checked across train, validation and test.
    A duplicate in two different splits is an error; duplicates within one split are
    tolerated because the source image may contain several signs.
    """
    raw_dir, crop_dir = Path(raw_dir), Path(crop_dir)
    class_names = _class_names(raw_dir)
    rows: list[tuple] = []
    bad: list[dict] = []
    seen_ids: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        split_dir = crop_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for file in _split_files(raw_dir, split):
            table = pq.read_table(
                file, columns=["image", "image_id", "width", "height", "objects"])
            for source_index, item in enumerate(table.to_pylist()):
                image_id = item["image_id"]
                image_bytes = item["image"]["bytes"]
                if not image_bytes:
                    bad.append({"index": source_index, "path": str(file),
                                "problem": "missing image bytes"})
                    continue
                source_hash = hashlib.sha256(image_bytes).hexdigest()
                previous_split = seen_ids.get(image_id)
                if previous_split is not None and previous_split != split:
                    raise ValueError(
                        f"Duplicate image id '{image_id}' across splits "
                        f"{previous_split} and {split}")
                previous_split = seen_hashes.get(source_hash)
                if previous_split is not None and previous_split != split:
                    raise ValueError(
                        f"Duplicate image bytes across splits {previous_split} and {split}")
                seen_ids[image_id] = split
                seen_hashes[source_hash] = split
                try:
                    image = Image.open(BytesIO(image_bytes)).convert("RGB")
                except OSError as exc:
                    bad.append({"index": source_index, "path": str(file),
                                "problem": f"cannot read image: {exc}"})
                    continue
                objects = item["objects"]
                for box_index, (bbox, class_id) in enumerate(
                        zip(objects["bbox"], objects["category"])):
                    x, y, width, height = map(float, bbox)
                    if width <= 0 or height <= 0 or x < 0 or y < 0:
                        bad.append({"index": source_index, "path": str(file),
                                    "problem": f"invalid box {box_index}"})
                        continue
                    x2, y2 = x + width, y + height
                    if x2 > image.width or y2 > image.height:
                        bad.append({"index": source_index, "path": str(file),
                                    "problem": f"box {box_index} outside image"})
                        continue
                    crop = image.crop((round(x), round(y), round(x2), round(y2)))
                    if crop.width < 1 or crop.height < 1:
                        bad.append({"index": source_index, "path": str(file),
                                    "problem": f"empty box {box_index}"})
                        continue
                    crop_path = split_dir / f"{image_id}_{box_index}.jpg"
                    crop.save(crop_path, format="JPEG", quality=95)
                    rows.append((crop_path, int(class_id), f"{image_id}_{box_index}",
                                 crop.width, crop.height, split, image_id, source_hash))
    return pd.DataFrame(rows, columns=COLUMNS), class_names, bad
