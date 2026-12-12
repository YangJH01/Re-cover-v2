"""Frozen image features. No external inference service or project-specific presets."""

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .inputs import MEAN, PATCH, REVISION, STD, grid_size, open_rgb, resize_grid

__all__ = ["MODEL", "PATCH", "REVISION", "PatchEncoder", "grid_size", "open_rgb"]
MODEL = "facebook/dinov2-small"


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
        self.mean = torch.tensor(MEAN, device=self.device)[:, None, None]
        self.std = torch.tensor(STD, device=self.device)[:, None, None]

    @torch.inference_mode()
    def __call__(self, image: Image.Image, grid, *, intermediate=False, depth=None):
        """Return normalized CHW features, final layer first. Skip the CLS token."""
        w, h = grid
        resized = resize_grid(image, grid)
        pixels = torch.from_numpy(np.array(resized)).to(self.device).permute(2, 0, 1) / 255
        output = self.model(
            pixel_values=((pixels - self.mean) / self.std)[None],
            output_hidden_states=intermediate or depth is not None,
        )
        layers = [output.last_hidden_state]
        if intermediate:
            layers.append(output.hidden_states[8])
        tokens = torch.cat([F.normalize(a[0, 1:], dim=-1) for a in layers], dim=-1)
        patches = tokens.T.reshape(-1, h, w).contiguous()
        if depth is not None:
            return patches, depth(output.hidden_states, h, w)[0, 0]
        return patches
