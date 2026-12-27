from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data.data_loader import load_manifest, load_split
from src.inference.predictor import default_checkpoint
from src.utils.config import load_config, run_name


def test_dataset_configs_have_separate_paths():
    allemand = load_config(dataset="allemagne")
    maroc = load_config(dataset="maroc")

    assert allemand["dataset"] == "allemagne"
    assert maroc["dataset"] == "maroc"
    assert allemand["data"]["processed_dir"] == "data/processed/allemagne"
    assert maroc["data"]["processed_dir"] == "data/processed/maroc"
    assert run_name(allemand) == "allemagne"
    assert run_name(maroc) == "maroc"
    assert default_checkpoint(allemand, "best").name == "best.pt"
    assert default_checkpoint(maroc, "best").name == "best.pt"


def test_load_manifest_from_dataset_directory(tmp_path):
    frame = pd.DataFrame({"path": ["one.jpg"], "class_id": [0], "split": ["test"]})
    frame.to_csv(tmp_path / "manifest.csv", index=False)
    cfg = {"data": {"processed_dir": tmp_path}}

    loaded = load_manifest(cfg)

    assert loaded.to_dict("records") == frame.to_dict("records")


def test_maroc_val_alias_loads_validation_split():
    cfg = load_config(dataset="maroc")
    images, labels = load_split(cfg, "val")

    assert len(images) == len(labels) == 1317


def test_app_dataset_selector_switches_to_maroc():
    at = AppTest.from_file(Path(__file__).parents[1] / "app.py").run()
    assert not at.exception

    at.segmented_control(key="dataset").select("Maroc").run()

    assert not at.exception
    assert at.session_state["dataset"] == "Maroc"
