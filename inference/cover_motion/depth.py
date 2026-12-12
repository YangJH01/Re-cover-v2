"""A relative-depth decoder adapted to the intermediate layers of the existing DINOv2 encoder."""

import torch
from safetensors import safe_open
from torch.nn import functional as F

from .inputs import DEPTH_FORMAT, REVISION

STAGES = (3, 6, 9, 12)


class SharedDepth(torch.nn.Module):
    """Reuse four token grids, with the learned alignment folded into each projection."""

    def __init__(self):
        super().__init__()
        from transformers import DepthAnythingConfig
        from transformers.models.depth_anything.modeling_depth_anything import (
            DepthAnythingDepthEstimationHead,
            DepthAnythingNeck,
        )

        cfg = DepthAnythingConfig(
            patch_size=14,
            reassemble_hidden_size=384,
            neck_hidden_sizes=[48, 96, 192, 384],
            fusion_hidden_size=64,
            head_hidden_size=32,
            head_in_index=-1,
            reassemble_factors=[4, 2, 1, 0.5],
        )
        self.neck = DepthAnythingNeck(cfg)
        self.head = DepthAnythingDepthEstimationHead(cfg)

    def forward(self, states, h, w):
        # The estimates are relative. Keep the fused 8x grid and skip the
        # larger image-sized upsampling used by the original training teacher.
        layers = tuple(F.layer_norm(states[i], (384,)) for i in STAGES)
        last = self.neck(layers, h, w)[-1]
        head = self.head
        return F.relu(head.conv3(F.relu(head.conv2(head.conv1(last)))))


def load_depth(path, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format") != DEPTH_FORMAT
            or meta.get("encoder_revision") != REVISION
            or meta.get("stages") != ",".join(map(str, STAGES))
        ):
            raise ValueError("Expected a matching shared depth decoder")
        model = SharedDepth()
        model.load_state_dict({k: f.get_tensor(k) for k in f.offset_keys()})
    return model.to(device).eval()
