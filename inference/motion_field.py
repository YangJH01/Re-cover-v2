"""Periodic backward warps driven by a screen-space displacement field."""

import cv2
import numpy as np


class FlowField:
    """Per-pixel travel in pixels per cycle, positive right and down.

    Opacity blends the result with the source. Phase mix blends two flows
    a quarter cycle apart, distributing their resets across the image.
    """

    def __init__(self, dx, dy, *, opacity=None, phase_mix=None):
        self.dx = np.asarray(dx, dtype=np.float32)
        self.dy = np.asarray(dy, dtype=np.float32)
        if self.dx.ndim != 2 or not self.dx.size or self.dx.shape != self.dy.shape:
            raise ValueError("dx and dy must be matching non-empty H x W arrays")
        if not np.isfinite(self.dx).all() or not np.isfinite(self.dy).all():
            raise ValueError("displacements must be finite")
        self.opacity = self._weight(opacity)
        self.phase_mix = self._weight(phase_mix)
        h, w = self.dx.shape
        self.x = np.arange(w, dtype=np.float32)
        self.y = np.arange(h, dtype=np.float32)[:, None]

    def _weight(self, value):
        if value is None:
            return None
        weight = np.asarray(value, dtype=np.float32)
        if weight.shape != self.dx.shape or not np.all((weight >= 0) & (weight <= 1)):
            raise ValueError("blend weights must match the field and be in [0, 1]")
        return weight

    @classmethod
    def from_water_flow(cls, rg, size, *, strength, phase_texture, phase_scale):
        """Decode a uint8 RG sampling map and a tiled uint8 phase plane.

        Size is (width, height). Schedule cycles separately from these maps.
        """
        if rg.dtype != np.uint8 or rg.ndim != 3 or rg.shape[2] != 2 or not rg.size:
            raise ValueError("rg must be a non-empty uint8 H x W x 2 array")
        if phase_texture.dtype != np.uint8 or phase_texture.ndim != 2 or not phase_texture.size:
            raise ValueError("phase_texture must be a non-empty uint8 plane")
        w, h = size
        if min(w, h) < 1 or not np.isfinite([strength, phase_scale]).all():
            raise ValueError("expected positive dimensions and finite flow parameters")
        uv = cv2.resize(rg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        uv = (uv / 255 - 0.498) * 2
        opacity = np.minimum(np.linalg.norm(uv, axis=2), 1)
        # Sampling offsets point opposite to apparent motion. Scale each
        # component by its own axis, including on non-square images.
        dx = uv[..., 0] * (-0.1 * strength * w)
        dy = uv[..., 1] * (-0.1 * strength * h)

        ph, pw = phase_texture.shape
        x = (np.arange(w, dtype=np.float32) + 0.5) * (phase_scale * pw / w) - 0.5
        y = (np.arange(h, dtype=np.float32) + 0.5) * (phase_scale * ph / h) - 0.5
        phase = cv2.remap(phase_texture.astype(np.float32) / 255, *np.meshgrid(x, y),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        t = np.clip((phase - 0.2) / 0.6, 0, 1)
        return cls(dx, dy, opacity=opacity, phase_mix=t * t * (3 - 2 * t))

    def _pair(self, image, phase):
        # Each sample wraps only when its contribution reaches zero.
        def sample(offset):
            return cv2.remap(image, self.x - self.dx * offset, self.y - self.dy * offset,
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        p = phase % 1
        weight = 1 - abs(2 * p - 1)
        return sample(p - 0.5) * weight + sample((p + 0.5) % 1 - 0.5) * (1 - weight)

    def render(self, image, phase):
        """Return an RGB float32 frame. Phase advances by 1 per cycle."""
        if image.shape != (*self.dx.shape, 3) or not np.isfinite(phase):
            raise ValueError("expected a matching RGB image and a finite phase")
        source = np.asarray(image, dtype=np.float32)
        result = self._pair(source, phase)
        if self.phase_mix is not None:
            shifted = self._pair(source, phase + 0.25)
            result += (shifted - result) * self.phase_mix[..., None]
        if self.opacity is not None:
            result = source + (result - source) * self.opacity[..., None]
        return result
