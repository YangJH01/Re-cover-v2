"""Predict relative flow, color-change rank and a sign-invariant motion axis."""

import math

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .geometry import PatchGeometry
from .inputs import REVISION


class DynamicsHead(nn.Module):
    """Shared patch features for flow rank, brightness rank and the sign-free axis of motion."""

    def __init__(self, width=80, geometry=True, residual=False, axis=True):
        super().__init__()
        self.channels = 768
        self.with_geometry = geometry
        self.residual = residual
        self.with_axis = axis
        self.width = width
        self.project = nn.Conv2d(777 if geometry else 768, width, 1)
        self.mid = nn.Sequential(
            nn.GELU(),
            nn.Dropout2d(0.18),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Dropout2d(0.13),
        )
        self.out = nn.Conv2d(width, 4 if axis else 2, 1)

    def forward(self, patches, detail, valid=None):
        x = patches * math.sqrt(384)
        if self.with_geometry:
            x = torch.cat([x, detail * 6], 1)
        y = self.project(x)
        if valid is not None:
            y = y * valid
        z = self.out(self.mid(y))
        if not (self.residual and self.with_axis):
            return z
        return torch.cat([z[:, :2], z[:, 2:] - detail[:, :2] * 0.40 - detail[:, 3:5] * 0.26], 1)


class ActivityModel(nn.Module):
    """Independent fits share the frozen backbone and texture features."""

    channels = 768

    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)
        self.geometry = PatchGeometry()

    def forward(self, features, pixels):
        detail = self.geometry(pixels)
        return torch.stack([h(features, detail) for h in self.heads]).mean(0)


def activity_loss(pred, ranks, axis, axis_weight, valid, *, direction_scale=0.25):
    """Rank flow and color change separately. Ignore ambiguous directions in still areas."""
    loc = F.binary_cross_entropy_with_logits(pred[:, :2], ranks, reduction="none")
    error = loc[:, :1] + 0.4 * loc[:, 1:2]
    if pred.shape[1] == 4:
        delta = F.smooth_l1_loss(pred[:, 2:4], axis, beta=0.35, reduction="none")
        error = error + direction_scale * axis_weight * delta.sum(1, keepdim=True)
    weight = valid.to(dtype=error.dtype)
    return (error * weight).sum() / weight.sum().clamp_min(1)


RESPONSE_FORMAT = "cover-response-v1"


def save_activity(heads, path, *, response=False):
    if not 1 <= len(heads) <= 5 or any(
        not h.with_geometry or not h.with_axis or h.residual or h.width != heads[0].width for h in heads
    ):
        raise ValueError("Use matching four-output activity heads with geometry")
    metadata = {
        "format": RESPONSE_FORMAT if response else "cover-activity-v2",
        "encoder_revision": REVISION,
        "members": str(len(heads)),
        "width": str(heads[0].width),
    }
    save_file(ActivityModel(heads).state_dict(), str(path), metadata=metadata)


def load_activity(path, device, *, response=False):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        expected = RESPONSE_FORMAT if response else "cover-activity-v2"
        if meta.get("format") != expected or meta.get("encoder_revision") != REVISION:
            raise ValueError("Expected a matching activity checkpoint")
        n = int(meta["members"])
        width = int(meta["width"])
        if not 1 <= n <= 5 or width not in (48, 64, 80, 96, 128):
            raise ValueError("Unsupported activity dimensions")
        model = ActivityModel([DynamicsHead(width=width, residual=False) for _ in range(n)])
        model.load_state_dict({k: f.get_tensor(k) for k in f.offset_keys()})
    return model.to(device).eval()
