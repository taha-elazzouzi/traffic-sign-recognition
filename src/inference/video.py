"""Video and webcam classification.

This project has a classifier, not a sign detector: each frame's central square
is classified, so the sign must be held inside that square.

    python -m src.inference.video                 # live webcam, press q to quit
    python -m src.inference.video --source a.mp4
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator

import cv2
import numpy as np
from PIL import Image

from src.inference.predictor import MODEL_NAMES, Prediction, Predictor, default_checkpoint
from src.utils.config import load_config


def center_box(width: int, height: int, fraction: float) -> tuple[int, int, int, int]:
    side = int(min(width, height) * fraction)
    x, y = (width - side) // 2, (height - side) // 2
    return x, y, x + side, y + side


def classify_frame(predictor: Predictor, frame: np.ndarray,
                   fraction: float) -> tuple[Prediction, np.ndarray]:
    """Classify the central square of a BGR frame and draw the result on a copy."""
    x1, y1, x2, y2 = center_box(frame.shape[1], frame.shape[0], fraction)
    crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    result = predictor.predict(Image.fromarray(crop))
    out = frame.copy()
    color = (0, 180, 255) if result.uncertain else (80, 180, 40)
    label = "Uncertain" if result.uncertain else f"{result.best.name} {result.best.confidence:.0f}%"
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return result, out


def read_frames(source, every: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Cannot open video source: {source}")
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % every == 0:
                yield index, frame
            index += 1
    finally:
        capture.release()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="0", help="camera index or video file")
    p.add_argument("--dataset", choices=("allemagne", "maroc"), default="allemagne")
    p.add_argument("--model", choices=(*MODEL_NAMES, "best"), default="best")
    p.add_argument("--box", type=float, default=0.5, help="square size as a fraction of the frame")
    args = p.parse_args()
    cfg = load_config(dataset=args.dataset)
    predictor = Predictor(default_checkpoint(cfg, args.model), cfg["inference"]["confidence_threshold"])
    source = int(args.source) if args.source.isdigit() else args.source
    try:
        for _, frame in read_frames(source):
            _, annotated = classify_frame(predictor, frame, args.box)
            cv2.imshow("Traffic sign recognition (q to quit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except OSError as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
