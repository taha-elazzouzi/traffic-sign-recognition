"""Log dataset runs to MLflow and select the best validation checkpoint."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlflow
import mlflow.pytorch

from src.evaluation.evaluator import evaluate
from src.models.model_factory import MODEL_NAMES, load_checkpoint
from src.utils.config import load_config, resolve, run_name


def _flat_params(cfg: dict) -> dict[str, str]:
    params = {"dataset": cfg["dataset"], "seed": str(cfg["seed"])}
    for section, values in cfg.items():
        if section in ("dataset", "seed") or not isinstance(values, dict):
            continue
        for key, value in values.items():
            params[f"{section}.{key}"] = json.dumps(value, sort_keys=True)
    return params


def _history(dataset: str, model: str) -> dict:
    path = resolve("artifacts/training") / dataset / f"{model}_history.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing training history: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _test_metrics(dataset: str, model: str) -> dict:
    path = resolve("artifacts/evaluation") / dataset / f"{model}_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing test metrics: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("allemagne", "maroc"), required=True)
    args = parser.parse_args(argv)
    cfg = load_config(dataset=args.dataset)
    dataset = run_name(cfg)
    db = resolve("mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    mlflow.set_experiment(f"traffic-sign-{dataset}")

    evaluate(cfg)
    validation = {}
    for model in MODEL_NAMES:
        history = _history(dataset, model)
        test = _test_metrics(dataset, model)
        checkpoint = resolve("artifacts/models") / dataset / f"{model}.pt"
        with mlflow.start_run(run_name=f"{dataset}-{model}"):
            mlflow.log_params(_flat_params(cfg))
            mlflow.log_param("model", model)
            mlflow.log_param("checkpoint", checkpoint.as_posix())
            for epoch in history["history"]:
                mlflow.log_metrics({
                    "train_loss": epoch["train_loss"],
                    "train_accuracy": epoch["train_acc"],
                    "validation_loss": epoch["val_loss"],
                    "validation_accuracy": epoch["val_acc"],
                    "learning_rate": epoch["lr"],
                }, step=epoch["epoch"])
            mlflow.log_metrics({
                key: value for key, value in test.items()
                if isinstance(value, (int, float)) and key not in ("samples",)
            })
            mlflow.log_metric("duration_seconds", history["seconds"])
            loaded, _ = load_checkpoint(checkpoint)
            mlflow.pytorch.log_model(
                loaded, artifact_path="model", serialization_format="pickle")
            mlflow.log_artifact(str(checkpoint))
        best = min(history["history"], key=lambda row: row["val_loss"])
        validation[model] = (best["val_loss"], checkpoint)

    best_model = min(validation, key=lambda name: validation[name][0])
    best_path = resolve("artifacts/models") / dataset / "best.pt"
    shutil.copy2(validation[best_model][1], best_path)
    print(f"Best validation model: {best_model} (val_loss={validation[best_model][0]:.6f})")
    print(f"Copied to {best_path}")


if __name__ == "__main__":
    main()
