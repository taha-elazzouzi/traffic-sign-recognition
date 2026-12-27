"""Single-image prediction from a trained checkpoint.

    python -m src.inference.predictor path/to/image.png --model mobilenet_v3
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from src.data.classes import class_description, class_name
from src.data.preprocessing import InvalidImageError, preprocess
from src.models.model_factory import MODEL_NAMES, load_checkpoint
from src.utils.config import load_config, resolve, run_name
from src.utils.seed import get_device


@dataclass
class Candidate:
    class_id: int
    name: str
    description: str
    confidence: float  # percent


@dataclass
class Prediction:
    top: list[Candidate]
    probabilities: dict[str, float]  # class name -> percent
    uncertain: bool

    @property
    def best(self) -> Candidate:
        return self.top[0]


class Predictor:
    def __init__(self, checkpoint: str | Path, threshold: float = 0.70, device=None):
        self.device = device or get_device()
        self.model, self.ckpt = load_checkpoint(checkpoint, self.device)
        self.threshold = threshold
        ids = self.ckpt["class_ids"]
        self.class_names = self.ckpt.get("class_names") or [class_name(i) for i in ids]
        self.class_descriptions = self.ckpt.get("class_descriptions")
        if self.class_descriptions is None:
            self.class_descriptions = [class_description(i) for i in ids]

    @torch.inference_mode()
    def predict(self, image, top_k: int = 3) -> Prediction:
        """`image` is a path, file object or PIL image showing one cropped sign."""
        x = preprocess(image, self.ckpt["image_size"], self.ckpt["mean"], self.ckpt["std"])
        probs = self.model(x.unsqueeze(0).to(self.device)).softmax(1)[0].cpu()
        ids = self.ckpt["class_ids"]
        values, indices = probs.topk(min(top_k, len(ids)))
        top = [Candidate(ids[i], self.class_names[i], self.class_descriptions[i], v * 100)
               for v, i in zip(values.tolist(), indices.tolist())]
        return Prediction(
            top=top,
            probabilities={name: p * 100
                           for name, p in zip(self.class_names, probs.tolist())},
            uncertain=values[0].item() < self.threshold,
        )


def default_checkpoint(cfg: dict, model: str) -> Path:
    filename = "best.pt" if model == "best" else f"{model}.pt"
    return resolve("artifacts/models") / run_name(cfg) / filename


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--dataset", choices=("allemagne", "maroc"), default="allemagne")
    p.add_argument("--model", choices=(*MODEL_NAMES, "best"), default="best")
    p.add_argument("--classes")
    args = p.parse_args()
    cfg = load_config(dataset=args.dataset, classes=args.classes)
    try:
        predictor = Predictor(default_checkpoint(cfg, args.model),
                              cfg["inference"]["confidence_threshold"])
        result = predictor.predict(args.image)
    except (InvalidImageError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if result.uncertain:
        print("UNCERTAIN: confidence is below the threshold.")
    print(f"{result.best.name} ({result.best.confidence:.2f}%) - {result.best.description}")
    for i, c in enumerate(result.top, 1):
        print(f"  {i}. {c.name}: {c.confidence:.2f}%")


if __name__ == "__main__":
    main()
