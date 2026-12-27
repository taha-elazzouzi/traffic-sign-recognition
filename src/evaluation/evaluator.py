"""Evaluate every trained model on the official held-out test set.

    python -m src.evaluation.evaluator
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import pandas as pd
import torch

from src.data.data_loader import load_manifest, make_loader
from src.evaluation.metrics import compute_metrics
from src.models.model_factory import DISPLAY_NAMES, MODEL_NAMES, load_checkpoint
from src.utils.config import load_config, resolve, run_name
from src.utils.seed import get_device
from src.visualization.plots import plot_comparison, plot_confusion, plot_errors, plot_history


@torch.inference_mode()
def predict_loader(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    truths, probs = [], []
    for x, y in loader:
        probs.append(model(x.to(device)).softmax(1).cpu().numpy())
        truths.append(y.numpy())
    probs = np.concatenate(probs)
    return np.concatenate(truths), probs.argmax(1), probs.max(1)


@torch.inference_mode()
def latency_ms(model, size: int, runs: int = 100) -> float:
    """Median single-image CPU forward time."""
    model = model.to("cpu").eval()
    x = torch.zeros(1, 3, size, size)
    times = []
    for _ in range(runs + 10):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times[10:]))


def evaluate(cfg: dict) -> pd.DataFrame:
    run = run_name(cfg)
    out = resolve("artifacts/evaluation") / run
    out.mkdir(parents=True, exist_ok=True)
    figures = resolve("artifacts/figures") / run
    figures.mkdir(parents=True, exist_ok=True)
    device = get_device()
    loader = make_loader(cfg, "test")
    name_map = dict(zip(cfg["data"]["class_ids"], cfg["data"]["class_names"]))
    names = [name_map[c] for c in cfg["data"]["classes"]]
    manifest = load_manifest(cfg)
    test_rows = manifest[(manifest.split == "test") & manifest.class_id.isin(cfg["data"]["classes"])]
    summary = []
    for model_name in MODEL_NAMES:
        path = resolve("artifacts/models") / run / f"{model_name}.pt"
        if not path.exists():
            print(f"Skipping {model_name}: not trained")
            continue
        model, ckpt = load_checkpoint(path, device)
        if ckpt["class_ids"] != cfg["data"]["classes"]:
            raise ValueError(f"{path} was trained on different classes")
        y_true, y_pred, confidence = predict_loader(model, loader, device)
        m = compute_metrics(y_true, y_pred, names)
        sure = confidence >= cfg["inference"]["confidence_threshold"]
        m.update(
            model=model_name, best_epoch=ckpt.get("epoch"), val_accuracy=ckpt.get("val_acc"),
            parameters=sum(p.numel() for p in model.parameters()),
            size_mb=path.stat().st_size / 1e6,
            cpu_latency_ms=latency_ms(model, ckpt["image_size"]),
            machine=platform.processor() or platform.machine(),
            coverage_at_threshold=float(sure.mean()),
            accuracy_at_threshold=float((y_true[sure] == y_pred[sure]).mean()) if sure.any() else None,
        )
        (out / f"{model_name}_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        (out / f"{model_name}_classification_report.txt").write_text(m["report_text"], encoding="utf-8")
        preds = pd.DataFrame({"path": test_rows.path.values, "true": [names[i] for i in y_true],
                              "predicted": [names[i] for i in y_pred], "confidence": confidence})
        preds.to_csv(out / f"{model_name}_predictions.csv", index=False)
        plot_confusion(np.array(m["confusion_matrix"]), names, model_name, figures)
        plot_errors(preds[preds.true != preds.predicted], model_name, figures)
        summary.append({
            "model": DISPLAY_NAMES[model_name], "test_accuracy": m["accuracy"],
            "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
            "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
            "errors": int((y_true != y_pred).sum()), "test_images": len(y_true),
            "parameters": m["parameters"], "size_mb": m["size_mb"],
            "cpu_latency_ms": m["cpu_latency_ms"],
        })
    if not summary:
        raise SystemExit("No trained models found. Run the training commands first.")
    table = pd.DataFrame(summary)
    table.to_csv(out / "comparison.csv", index=False)
    plot_comparison(table, figures)
    plot_history(cfg)
    return table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("allemagne", "maroc"), default="allemagne")
    p.add_argument("--classes")
    args = p.parse_args()
    table = evaluate(load_config(dataset=args.dataset, classes=args.classes))
    print(table.T.to_string(header=False))


if __name__ == "__main__":
    main()
