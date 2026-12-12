"""Small motion-choice networks sharing the existing image patch encoder."""

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from ..inputs import REVISION
from .vision import CHOICES

FORMAT = "cover-choice-v1"


class ChoiceHead(nn.Module):
    channels = 768

    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(768))
        self.register_buffer("std", torch.ones(768))
        self.layers = nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Linear(128, len(CHOICES)))

    def forward(self, pooled):
        return self.layers(((pooled - self.mu) / self.std).clamp(-6, 6))


class MotionChoice(nn.Module):
    """Pool patches once. Combine the members' logits before normalization."""

    channels = 768

    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)

    def forward(self, spatial):
        pooled = spatial.mean(dim=(2, 3))
        return torch.stack([member(pooled) for member in self.heads]).mean(0).softmax(1)


def choice_loss(logits, target, agreed):
    """Keep the distribution of both teacher votes, discount unstable examples."""
    weight = torch.where(agreed, 1.0, 0.46)
    error = F.cross_entropy(logits, target, reduction="none")
    return (error * weight).sum() / weight.sum()


def save_choice(heads, path):
    if not 1 <= len(heads) <= 5:
        raise ValueError("Expected one to five motion choice heads")
    meta = {
        "format": FORMAT,
        "encoder_revision": REVISION,
        "members": str(len(heads)),
        "choices": ",".join(CHOICES),
    }
    save_file(MotionChoice(heads).state_dict(), str(path), metadata=meta)


def load_choice(path, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format") != FORMAT
            or meta.get("encoder_revision") != REVISION
            or meta.get("choices") != ",".join(CHOICES)
            or meta.get("members") not in ("1", "2", "3", "4", "5")
        ):
            raise ValueError("Expected a matching motion choice checkpoint")
        result = MotionChoice([ChoiceHead() for _ in range(int(meta["members"]))])
        result.load_state_dict({k: f.get_tensor(k) for k in f.offset_keys()})
    if any(not torch.isfinite(t).all() for t in result.state_dict().values()) or any(
        (h.std <= 0).any() for h in result.heads
    ):
        raise ValueError("Invalid motion choice weights")
    return result.to(device).eval()
