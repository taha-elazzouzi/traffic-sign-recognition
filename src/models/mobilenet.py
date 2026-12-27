"""Model B: MobileNetV3-Small transfer learning."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def use_se_before_activation(net: nn.Module) -> None:
    """Match the d-li14 layer order: depthwise -> BN -> squeeze-excite -> activation.

    torchvision applies the activation first. Loading d-li14 weights without this
    change gives wrong ImageNet predictions although every tensor shape matches.
    """
    for module in net.features:
        block = getattr(module, "block", None)
        if block is not None and len(block) == 4:  # expand, depthwise, SE, project
            if type(block[2]).__name__ != "SqueezeExcitation":
                continue
            act = block[1][2]
            block[1][2] = nn.Identity()
            block[2].register_forward_hook(lambda _m, _i, out, act=act: act(out))
    for module in net.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps = 1e-5


def read_weights(path: str | Path) -> tuple[dict, bool]:
    """Return (torchvision-keyed state dict, needs_se_reorder)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "conv.0.weight" not in state:  # already in torchvision format
        return state, False
    target = mobilenet_v3_small().state_dict()
    keep = lambda d: [k for k in d if not k.endswith("num_batches_tracked")]
    source_keys, target_keys = keep(state), keep(target)
    if len(source_keys) != len(target_keys):
        raise ValueError("Unrecognised MobileNetV3-Small weight file")
    for s, t in zip(source_keys, target_keys):
        target[t] = state[s].reshape(target[t].shape)
    return target, True


class MobileNetV3Transfer(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True,
                 pretrained_weights: str | None = None, se_before_activation: bool = False,
                 input_upscale: int | None = 96, strategy: str = "full",
                 unfrozen_blocks: int = 4, dropout: float = 0.2):
        super().__init__()
        if strategy not in ("head", "partial", "full"):
            raise ValueError(f"Unknown strategy: {strategy}")
        state = None
        if pretrained and pretrained_weights:
            state, se_before_activation = read_weights(pretrained_weights)
        official = MobileNet_V3_Small_Weights.DEFAULT if pretrained and state is None else None
        net = mobilenet_v3_small(weights=official)
        if state is not None:
            net.load_state_dict(state)
        if se_before_activation:
            use_se_before_activation(net)
        net.classifier[2] = nn.Dropout(dropout)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, num_classes)
        self.net = net
        self.se_before_activation = se_before_activation
        self.input_upscale = input_upscale
        self.strategy, self.unfrozen_blocks = strategy, unfrozen_blocks
        self._frozen: list[nn.Module] = []
        self.set_frozen(False)

    def set_frozen(self, warmup: bool) -> None:
        """warmup=True trains only the head; False applies the configured strategy."""
        blocks = list(self.net.features)
        if warmup or self.strategy == "head":
            self._frozen = blocks
        elif self.strategy == "partial":
            self._frozen = blocks[: len(blocks) - self.unfrozen_blocks]
        else:
            self._frozen = []
        for block in blocks:
            block.requires_grad_(block not in self._frozen)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        for block in getattr(self, "_frozen", []):
            block.eval()  # keep BatchNorm statistics of frozen layers fixed
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_upscale and x.shape[-1] != self.input_upscale:
            x = F.interpolate(x, size=self.input_upscale, mode="bilinear", align_corners=False)
        return self.net(x)
