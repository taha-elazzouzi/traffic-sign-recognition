"""Train one model.

    python -m src.training.train --model cnn
    python -m src.training.train --model mobilenet_v3 --classes all
"""
from __future__ import annotations

import argparse

from src.data.data_loader import make_loader
from src.models.model_factory import MODEL_NAMES, create_model, model_kwargs
from src.training.trainer import Trainer
from src.utils.config import load_config, run_name
from src.utils.seed import get_device, set_seed
from src.visualization.plots import plot_history


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--dataset", choices=("allemagne", "maroc"), default="allemagne")
    p.add_argument("--config")
    p.add_argument("--classes", help='"all" or comma-separated ids')
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--pretrained-weights", help="local MobileNetV3-Small weight file")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")
    p.add_argument("--max-minutes", type=float, help="pause cleanly after this long")
    args = p.parse_args(argv)

    cfg = load_config(args.config, args.classes, dataset=args.dataset)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.pretrained_weights:
        cfg["models"]["mobilenet_v3"]["pretrained_weights"] = args.pretrained_weights

    set_seed(cfg["seed"])
    device = get_device()
    kwargs = model_kwargs(cfg, args.model)
    model = create_model(args.model, len(cfg["data"]["classes"]), kwargs)
    trainer = Trainer(cfg, args.model, model, kwargs, device)
    if args.resume and trainer.last_path.exists():
        trainer.resume()
    train_loader, val_loader = make_loader(cfg, "train"), make_loader(cfg, "val")
    trainer.log.info(f"device={device} train={len(train_loader.dataset)} val={len(val_loader.dataset)}")
    try:
        done = trainer.fit(train_loader, val_loader, max_minutes=args.max_minutes)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise SystemExit("GPU out of memory. Retry with --batch-size 16") from exc
        raise
    plot_history(cfg)
    if done:
        print(f"Best model: artifacts/models/{run_name(cfg)}/{args.model}.pt")


if __name__ == "__main__":
    main()
