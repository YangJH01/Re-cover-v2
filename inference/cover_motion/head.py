"""Trainable, fully convolutional head on top of frozen image patches."""

import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .encoder import REVISION

EFFECTS = ("flow", "shake", "wave", "foliage", "ripple")
ARCHITECTURES = ("linear", "point", "spatial")


class MotionHead(nn.Module):
    """Output order: flow xy, shake xy, then one activity logit per effect."""

    def __init__(self, architecture="spatial", channels=384, width=64):
        super().__init__()
        if architecture not in ARCHITECTURES or channels not in (384, 768) or width not in (32, 64, 128):
            raise ValueError("Unsupported head configuration")
        self.architecture = architecture
        self.channels = channels
        self.width = width
        layers = []
        dim = channels
        if architecture != "linear":
            kernel = 3 if architecture == "spatial" else 1
            layers = [
                nn.Conv2d(dim, width, 1),
                nn.GELU(),
                nn.Dropout2d(0.15),
                nn.Conv2d(width, width, kernel, padding=kernel // 2),
                nn.GELU(),
                nn.Dropout2d(0.1),
            ]
            dim = width
        self.net = nn.Sequential(*layers, nn.Conv2d(dim, 4 + len(EFFECTS), 1))

    def forward(self, features):
        # Each group of 384 channels was independently L2 normalized.
        return self.net(features * math.sqrt(384))


def head_loss(pred, target, valid, *, positive_weight=3.0, smoothness=0.0, direction_weight=0.0):
    """See prepare_view for the target layout. Ignore padding on variable grids."""
    strength = target[:, 4:]
    region = F.binary_cross_entropy_with_logits(
        pred[:, 4:],
        strength,
        reduction="none",
        pos_weight=pred.new_tensor(positive_weight),
    ).mean(1, keepdim=True)
    delta = F.smooth_l1_loss(pred[:, :4], target[:, :4], reduction="none", beta=0.2)
    weight = strength[:, :2].repeat_interleave(2, 1)
    regression = (delta * (0.2 + weight)).mean(1, keepdim=True)
    loss = ((region + 2 * regression) * valid).sum() / valid.sum().clamp_min(1)
    if direction_weight:
        # The sign of an oscillating shake is interchangeable up to phase.
        # Only a directed flow gets this extra angle penalty.
        active = valid[:, 0] & (target[:, 4] > 0.1)
        cosine = F.cosine_similarity(pred[:, :2], target[:, :2], dim=1, eps=0.05)
        loss = loss + direction_weight * ((1 - cosine) * active).sum() / active.sum().clamp_min(1)
    if smoothness:
        for dim in (2, 3):
            keep = valid.narrow(dim, 1, valid.shape[dim] - 1) * valid.narrow(dim, 0, valid.shape[dim] - 1)
            # Let boundaries in the creator map interrupt the smoothness penalty.
            weight = torch.exp(-5 * target.diff(dim=dim).abs().amax(dim=1, keepdim=True))
            diff = pred[:, :4].diff(dim=dim).abs().mean(1, keepdim=True)
            loss = loss + smoothness * (diff * keep * weight).sum() / keep.sum().clamp_min(1)
    return loss


def save_head(model, path: Path, *, budget: int):
    metadata = {
        "architecture": model.architecture,
        "channels": str(model.channels),
        "width": str(model.width),
        "budget": str(budget),
        "encoder_revision": REVISION,
        "format": "cover-motion-v1",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(path), metadata=metadata)


def load_head(path: Path, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != "cover-motion-v1" or meta.get("encoder_revision") != REVISION:
            raise ValueError("Expected a cover-motion-v1 checkpoint and matching encoder")
        budget = int(meta["budget"])
        if budget not in (576, 1296):
            raise ValueError("Unknown training resolution")
        model = MotionHead(meta["architecture"], int(meta["channels"]), int(meta["width"]))
        model.load_state_dict({k: f.get_tensor(k) for k in f.offset_keys()})
    return model.eval().to(device), budget
