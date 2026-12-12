"""Fine texture and structure-tensor features on the same grid as DINO patches."""

import torch
from torch import nn
from torch.nn import functional as F

from .inputs import MEAN, PATCH, STD


class PatchGeometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        gx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        self.register_buffer("kernels", torch.stack([gx, gx.T])[:, None], persistent=False)
        self.register_buffer("mix", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1), persistent=False)

    def forward(self, pixels):
        rgb = pixels * self.std + self.mean
        lum = (rgb * self.mix).sum(1, keepdim=True)

        def avg(a):
            return F.avg_pool2d(a, PATCH)

        mu = avg(lum)
        deviation = (avg(lum * lum) - mu * mu).clamp_min(1e-7).sqrt()
        saturation = avg(rgb.amax(1, keepdim=True) - rgb.amin(1, keepdim=True))
        result = []
        for side in (1, 5):
            v = lum if side == 1 else F.avg_pool2d(lum, side, 1, padding=side // 2, count_include_pad=False)
            dx, dy = F.conv2d(F.pad(v, (1, 1, 1, 1), mode="reflect"), self.kernels).chunk(2, 1)
            energy = avg(dx.square() + dy.square())
            result.extend(
                (
                    avg(dx.square() - dy.square()) / (energy + 0.0001),
                    avg(2 * dx * dy) / (energy + 0.0001),
                    torch.log(energy + 0.0001) * 0.21 + 0.78,
                )
            )
        # Contrast, colourfulness and the two directions of luminance variation.
        return torch.cat(result + [deviation * 5 - 0.45, saturation * 1.8 - 0.6, mu - 0.45], 1)
