"""Model-agnostic, resumable training loop."""
from __future__ import annotations

import json
import time

import torch
from torch import nn

from src.models.model_factory import save_checkpoint
from src.training.callbacks import EarlyStopping
from src.utils.config import resolve, run_name
from src.utils.logger import get_logger


class Trainer:
    def __init__(self, cfg: dict, name: str, model: nn.Module, kwargs: dict,
                 device: torch.device):
        self.cfg, self.name, self.kwargs, self.device = cfg, name, kwargs, device
        self.model = model.to(device)
        t = cfg["training"]
        lr = cfg["models"][name]["learning_rate"]
        params = list(model.parameters())
        optimizers = {
            "adamw": lambda: torch.optim.AdamW(params, lr, weight_decay=t["weight_decay"]),
            "adam": lambda: torch.optim.Adam(params, lr, weight_decay=t["weight_decay"]),
            "sgd": lambda: torch.optim.SGD(params, lr, momentum=0.9, weight_decay=t["weight_decay"]),
        }
        self.optimizer = optimizers[t["optimizer"]]()
        if t["scheduler"] == "plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, factor=0.5, patience=2)
        elif t["scheduler"] == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, t["epochs"])
        else:
            self.scheduler = None
        self.amp = t["mixed_precision"] and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.stopper = EarlyStopping(t["early_stopping_patience"])
        self.criterion = nn.CrossEntropyLoss()
        run = run_name(cfg)
        self.best_path = resolve("artifacts/models") / run / f"{name}.pt"
        self.out_dir = resolve("artifacts/training") / run
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.last_path = self.out_dir / f"{name}_last.pt"
        self.history: list[dict] = []
        self.elapsed = 0.0
        self.log = get_logger("train", self.out_dir / f"{name}.log")

    def _epoch(self, loader, train: bool, limit: int | None) -> tuple[float, float]:
        self.model.train(train)
        loss_sum = correct = count = 0
        for i, (x, y) in enumerate(loader):
            if limit and i >= limit:
                break
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            with torch.set_grad_enabled(train), torch.autocast(self.device.type, enabled=self.amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)
            if train:
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
        return loss_sum / count, correct / count

    def resume(self) -> None:
        state = torch.load(self.last_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        if self.scheduler:
            self.scheduler.load_state_dict(state["scheduler"])
        self.history, self.elapsed = state["history"], state["elapsed"]
        self.stopper.best, self.stopper.bad_epochs = state["best"], state["bad_epochs"]
        torch.set_rng_state(state["rng"])

    def _save_state(self, loader_rng) -> None:
        torch.save({
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "history": self.history, "elapsed": self.elapsed, "best": self.stopper.best,
            "bad_epochs": self.stopper.bad_epochs, "rng": torch.get_rng_state(),
            "loader_rng": loader_rng,
        }, self.last_path)

    def fit(self, train_loader, val_loader, limit_batches: int | None = None,
            max_minutes: float | None = None) -> bool:
        """Train until done. Returns False if paused by `max_minutes` (use --resume)."""
        if self.history:
            state = torch.load(self.last_path, map_location="cpu", weights_only=True)
            train_loader.generator.set_state(state["loader_rng"])
        started = time.time()
        freeze_epochs = self.cfg["models"][self.name].get("freeze_epochs", 0)
        epochs = self.cfg["training"]["epochs"]
        for epoch in range(len(self.history) + 1, epochs + 1):
            if self.stopper.should_stop:
                break
            if hasattr(self.model, "set_frozen"):
                self.model.set_frozen(epoch <= freeze_epochs)
            t0 = time.time()
            lr = self.optimizer.param_groups[0]["lr"]
            train_loss, train_acc = self._epoch(train_loader, True, limit_batches)
            val_loss, val_acc = self._epoch(val_loader, False, limit_batches)
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            elif self.scheduler:
                self.scheduler.step()
            seconds = time.time() - t0
            self.elapsed += seconds
            self.history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                                 "val_loss": val_loss, "val_acc": val_acc, "lr": lr, "seconds": seconds})
            improved = self.stopper.step(val_loss)
            if improved:
                save_checkpoint(self.best_path, self.model, self.name, self.kwargs, self.cfg,
                                {"epoch": epoch, "val_loss": val_loss, "val_acc": val_acc})
            self.log.info(
                f"{self.name} epoch {epoch}/{epochs} train_loss {train_loss:.4f} acc {train_acc:.4f} "
                f"| val_loss {val_loss:.4f} acc {val_acc:.4f} | {seconds:.0f}s{' *best' if improved else ''}")
            self._save_state(train_loader.generator.get_state())
            self._write_history(complete=False)
            if (max_minutes and epoch < epochs and not self.stopper.should_stop
                    and time.time() - started + seconds * 1.1 > max_minutes * 60):
                self.log.info("Paused at the time limit; continue with --resume")
                return False
        self._write_history(complete=True)
        return True

    def _write_history(self, complete: bool) -> None:
        payload = {
            "model": self.name, "complete": complete, "device": self.device.type,
            "seconds": self.elapsed, "stopped_early": self.stopper.should_stop,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "config": self.cfg, "history": self.history,
        }
        path = self.out_dir / f"{self.name}_history.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
