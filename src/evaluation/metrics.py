"""Classification metrics (scikit-learn)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    labels = list(range(len(class_names)))
    out: dict = {"accuracy": float(accuracy_score(y_true, y_pred)), "samples": int(len(y_true))}
    for average in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=average, zero_division=0)
        out.update({f"{average}_precision": float(p), f"{average}_recall": float(r),
                    f"{average}_f1": float(f)})
    out["per_class"] = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0)
    out["report_text"] = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, digits=4, zero_division=0)
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out
