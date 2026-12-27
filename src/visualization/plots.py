"""All figures used by training, evaluation and the report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from src.utils.config import resolve, run_name

plt.switch_backend("Agg")
BLUE, RED, YELLOW = "#0B4F9C", "#C1121C", "#F2B705"
COLORS = {"cnn": BLUE, "mobilenet_v3": RED}
LABELS = {"cnn": "Custom CNN", "mobilenet_v3": "MobileNetV3-Small"}


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_history(cfg: dict) -> None:
    """Training/validation accuracy and loss curves for every trained model."""
    run = run_name(cfg)
    out = resolve("artifacts/figures") / run
    for path in (resolve("artifacts/training") / run).glob("*_history.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        h = pd.DataFrame(data["history"])
        name = data["model"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, key, title in zip(axes, ("acc", "loss"), ("Accuracy", "Loss")):
            ax.plot(h.epoch, h[f"train_{key}"], color=COLORS[name], label="Training (augmented)")
            ax.plot(h.epoch, h[f"val_{key}"], color="#22262B", linestyle="--", label="Validation")
            ax.set(title=f"{LABELS[name]}: {title.lower()}", xlabel="Epoch", ylabel=title)
            ax.grid(alpha=0.25)
            ax.legend()
        save_figure(fig, out / f"{name}_curves.png")


def plot_confusion(matrix: np.ndarray, names: list[str], model: str, out: Path) -> None:
    """Row-normalised colours, raw counts as annotations."""
    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    side = max(7, len(names) * 0.45)
    fig, ax = plt.subplots(figsize=(side * 1.15, side))
    sns.heatmap(share, annot=matrix if len(names) <= 15 else False, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, vmin=0, vmax=1, ax=ax,
                cbar_kws={"label": "Share of true class"})
    ax.set(title=f"{LABELS[model]}: test confusion matrix", xlabel="Predicted", ylabel="True")
    save_figure(fig, out / f"{model}_confusion_matrix.png")


def plot_errors(errors: pd.DataFrame, model: str, out: Path, limit: int = 12) -> None:
    """The most confident mistakes, useful for discussing failure cases."""
    path = out / f"{model}_errors.png"
    path.unlink(missing_ok=True)
    errors = errors.sort_values("confidence", ascending=False).head(limit)
    if errors.empty:
        return
    fig, axes = plt.subplots(3, 4, figsize=(11, 9))
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, errors.itertuples()):
        ax.imshow(Image.open(resolve(row.path)).convert("RGB"))
        ax.set_title(f"True: {row.true}\nPredicted: {row.predicted} ({row.confidence:.0%})", fontsize=8)
    fig.suptitle(f"{LABELS[model]}: most confident test errors")
    save_figure(fig, path)


def plot_comparison(table: pd.DataFrame, out: Path) -> None:
    metrics = ["test_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    titles = ["Accuracy", "Macro precision", "Macro recall", "Macro F1", "Weighted F1"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(metrics))
    width = 0.8 / len(table)
    for i, row in enumerate(table.itertuples()):
        values = [getattr(row, m) * 100 for m in metrics]
        color = BLUE if row.model == LABELS["cnn"] else RED
        bars = ax.bar(x + i * width - 0.4 + width / 2, values, width, label=row.model, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, titles)
    ax.set(ylim=(0, 108), ylabel="Percent", title="Test set comparison")
    ax.legend(loc="lower right")
    save_figure(fig, out / "model_comparison.png")
