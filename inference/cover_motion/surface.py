"""A compact context-conditioned material probe and a global subject estimate."""

import math

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .inputs import CONCEPTS, REVISION, SURFACES


class SurfaceHead(nn.Module):
    """Distill spatial and image-level supervision using one set of normalized tokens."""

    def __init__(self, channels=768, width=160, condition=True):
        super().__init__()
        self.channels = channels
        self.width = width
        self.condition = condition
        self.local = nn.Sequential(nn.Linear(channels, width), nn.GELU(), nn.Dropout(0.15))
        self.context = nn.Sequential(nn.Linear(channels, width), nn.GELU(), nn.Dropout(0.18))
        self.regions = nn.Sequential(
            nn.Linear(width * (2 if condition else 1), width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width, len(SURFACES)),
        )
        self.scene = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, len(CONCEPTS)))

    def forward(self, patches, average=None):
        x = patches[..., : self.channels] * math.sqrt(384)
        if average is None:
            global_feature = x.mean(1)
        else:
            global_feature = average[:, : self.channels] * math.sqrt(384)
        context = self.context(global_feature)
        local = self.local(x)
        if self.condition:
            local = torch.cat((local, context[:, None, :].expand_as(local)), dim=2)
        return self.regions(local), self.scene(context)


def distillation_loss(local_logits, context, material_targets, concept_targets, weight=0.13):
    """Keep both score calibration and the ordering of possible subjects."""
    maps = F.binary_cross_entropy_with_logits(local_logits, material_targets)
    scores = F.smooth_l1_loss(context, concept_targets, beta=0.6)
    ranking = F.kl_div(
        (context * 2.5).log_softmax(1), (concept_targets * 2.5).softmax(1), reduction="batchmean"
    )
    return maps + weight * (scores + 0.24 * ranking)


def save_surface(model, path):
    if model.channels not in (384, 768) or model.width not in (160, 224):
        raise ValueError("Unsupported surface dimensions")
    attributes = {
        "format": "cover-surface-v1",
        "channels": str(model.channels),
        "width": str(model.width),
        "condition": str(int(model.condition)),
        "surfaces": ",".join(SURFACES),
        "concepts": ",".join(CONCEPTS),
        "encoder_revision": REVISION,
    }
    save_file(model.state_dict(), str(path), metadata=attributes)


def load_surface(path, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format") != "cover-surface-v1"
            or meta.get("encoder_revision") != REVISION
            or meta.get("surfaces") != ",".join(SURFACES)
            or meta.get("concepts") != ",".join(CONCEPTS)
        ):
            raise ValueError("Expected a matching surface checkpoint")
        channels = int(meta["channels"])
        width = int(meta["width"])
        if channels not in (384, 768) or width not in (160, 224):
            raise ValueError("Unsupported surface dimensions")
        net = SurfaceHead(channels, width, meta["condition"] == "1")
        net.load_state_dict({k: f.get_tensor(k) for k in f.offset_keys()})
    return net.to(device).eval()
