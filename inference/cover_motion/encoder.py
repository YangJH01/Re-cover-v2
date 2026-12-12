"""Frozen image features. No external inference service or project-specific presets."""

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
PATCH = 14


def grid_size(image_size, budget=1296):
    """Return a patch grid (width, height), preserving the composition."""
    w, h = image_size
    if min(w, h) < 1 or not 1 / 4 <= w / h <= 4:
        raise ValueError("Expected a cover with aspect ratio from 1:4 to 4:1")
    return round(math.sqrt(budget * w / h)), round(math.sqrt(budget * h / w))


def open_rgb(path: Path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class PatchEncoder:
    def __init__(self, weights=None, device=None):
        from transformers import Dinov2Model

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        options = {"local_files_only": True} if weights else {"revision": REVISION}
        self.model = (
            Dinov2Model.from_pretrained(weights or MODEL, use_safetensors=True, **options)
            .eval()
            .requires_grad_(False)
            .to(self.device)
        )
        if self.model.config.hidden_size != 384 or self.model.config.patch_size != PATCH:
            raise ValueError("Expected a DINOv2 Small/14 checkpoint")
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]

    @torch.inference_mode()
    def __call__(self, image: Image.Image, grid, *, intermediate=False):
        """Return normalized CHW features, final layer first. Skip the CLS token."""
        w, h = grid
        resized = image.convert("RGB").resize((w * PATCH, h * PATCH), Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(np.array(resized)).to(self.device).permute(2, 0, 1) / 255
        output = self.model(
            pixel_values=((pixels - self.mean) / self.std)[None], output_hidden_states=intermediate
        )
        layers = [output.last_hidden_state]
        if intermediate:
            layers.append(output.hidden_states[8])
        tokens = torch.cat([F.normalize(a[0, 1:], dim=-1) for a in layers], dim=-1)
        return tokens.T.reshape(-1, h, w).contiguous()
