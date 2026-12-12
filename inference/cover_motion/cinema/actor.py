"""Distill selected object masks from a frozen patch grid. No image synthesis."""

import math

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from ..inputs import REVISION
from .roles import DETAILS, POINTS, ROLES

FORMAT = "cover-actors-v1"


class PointHead(nn.Module):
    """Predict the desired action at each location using local and whole-cover features."""

    channels = 768

    def __init__(self, path):
        super().__init__()
        weights = np.load(path, allow_pickle=False)
        if (
            not isinstance(weights, np.ndarray)
            or weights.shape != (2 * self.channels + 1, len(POINTS))
            or weights.dtype != np.float32
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Expected FP32 point coefficients [1537, 9]")
        self.register_buffer("weights", torch.from_numpy(weights))

    def forward(self, patches):
        local = patches @ self.weights[: self.channels]
        context = patches.mean(1, keepdim=True) @ self.weights[self.channels : -1]
        return local + context + self.weights[-1]


class ActorHead(nn.Module):
    """Independent sigmoid heatmaps allow the same pixel to have several roles."""

    channels = 768

    def __init__(self, context=False):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(768, 160), nn.GELU(), nn.Dropout(0.15))
        self.context = nn.Sequential(nn.Linear(768, 96), nn.GELU(), nn.Dropout(0.22)) if context else None
        self.head = nn.Sequential(
            nn.Linear(256 if context else 160, 128), nn.GELU(), nn.Dropout(0.13), nn.Linear(128, len(ROLES))
        )

    def forward(self, patches, average=None):
        scale = math.sqrt(384)
        local = self.local(patches * scale)
        if self.context is not None:
            mean = patches.mean(1) if average is None else average
            scene = self.context(mean * scale)
            local = torch.cat((local, scene[:, None, :].expand(-1, patches.shape[1], -1)), dim=2)
        return self.head(local)


class ActorModel(nn.Module):
    channels = 768

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, patches):
        return torch.stack([m(patches) for m in self.members]).mean(0).sigmoid()


def actor_loss(logits, target, present, importance):
    """Absent classes may have been omitted by the teacher. Penalize those less."""
    weights = (0.35 + 0.65 * present[:, None, :].float()) * importance
    error = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (error * weights * (1 + 2 * target)).mean()


def part_directions(centers, mean, covariance, ridge=0.001):
    """Fit one normalized discriminant per part using a shared background covariance."""
    delta = centers - mean
    if ridge:
        scale = covariance + np.eye(len(mean), dtype=mean.dtype) * ridge
        delta = np.linalg.solve(scale, delta.T).T.copy()
    else:
        delta = delta.astype(mean.dtype)
    norm = np.sqrt(np.maximum(((delta @ covariance) * delta).sum(1), 1e-8))
    weight = delta / norm[:, None]
    return weight, -mean @ weight.T


def save_actors(heads, path):
    if not 1 <= len(heads) <= 5 or len({h.context is not None for h in heads}) != 1:
        raise ValueError("Use matching actor heads")
    attrs = {
        "format": FORMAT,
        "roles": ",".join(ROLES),
        "context": str(int(heads[0].context is not None)),
        "members": str(len(heads)),
        "encoder_revision": REVISION,
    }
    save_file(ActorModel(heads).state_dict(), str(path), metadata=attrs)


def load_actors(path, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format") != FORMAT
            or meta.get("encoder_revision") != REVISION
            or meta.get("context") not in ("0", "1")
            or meta.get("members") not in ("1", "2", "3", "4", "5")
            or meta.get("roles") != ",".join(ROLES)
        ):
            raise ValueError("Expected a matching object mask checkpoint")
        model = ActorModel([ActorHead(meta["context"] == "1") for _ in range(int(meta["members"]))])
        model.load_state_dict({k: f.get_tensor(k) for k in f.offset_keys()})
    return model.to(device).eval()


def save_details(weight, bias, path):
    model = nn.Linear(768, len(DETAILS))
    model.load_state_dict({"weight": weight, "bias": bias})
    save_file(
        model.state_dict(),
        str(path),
        metadata={"format": "cover-details-v1", "encoder_revision": REVISION, "classes": ",".join(DETAILS)},
    )


def load_details(path, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format") != "cover-details-v1"
            or meta.get("encoder_revision") != REVISION
            or meta.get("classes") != ",".join(DETAILS)
        ):
            raise ValueError("Expected matching part detectors")
        model = nn.Linear(768, len(DETAILS))
        model.load_state_dict({k: f.get_tensor(k) for k in f.offset_keys()})
    return model.to(device).eval()
