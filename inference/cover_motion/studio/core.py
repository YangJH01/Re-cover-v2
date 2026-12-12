"""Common operations on an immutable source image and a periodic scene."""

from math import tau

import cv2
import numpy as np

from ..planner import blur, smoothstep
from ..render import Loop


def smooth(a, low=0.0, high=1.0):
    if np.isscalar(a):
        r = min(1.0, max(0.0, (a - low) / (high - low)))
        return r * r * (3 - 2 * r)
    return smoothstep(a, low, high)


def kernel(r):
    n = 2 * max(0, round(r)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def biggest(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return np.zeros(mask.shape, np.uint8)
    return (labels == 1 + np.argmax(stats[1:, 4])).astype(np.uint8)


def patch(grid, field):
    return cv2.resize(field, grid, interpolation=cv2.INTER_LINEAR)


def remap(source, x, y, *, clear=False):
    return cv2.remap(
        source,
        x.astype(np.float32, copy=False),
        y.astype(np.float32, copy=False),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT if clear else cv2.BORDER_REFLECT_101,
    )


def advect(source, x, y, dx, dy, strength):
    """Compose short backward steps when a large warp would fold near an anchor."""
    if strength > 1.0:
        half = np.dstack((dx, dy)).astype(np.float32) * 0.25
        for _ in range(2):
            half += remap(half, x - half[:, :, 0], y - half[:, :, 1])
        blend = smooth(strength, 1.0, 1.55)
        dx = dx + (half[:, :, 0] - dx) * blend
        dy = dy + (half[:, :, 1] - dy) * blend
    return remap(source, x - dx, y - dy)


def restore_border(rgb, mask, pad):
    """Extrapolate a narrow occluded rim, borrowing fine texture from the visible side."""
    hole = cv2.dilate(mask.astype(np.uint8), kernel(pad))
    if np.all(hole):
        return rgb.astype(np.float32)
    h, w = hole.shape
    size = (max(2, w // 2), max(2, h // 2))
    low = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    small = cv2.resize(hole, size, interpolation=cv2.INTER_NEAREST)
    low = patch((w, h), cv2.inpaint(low, small, 3, cv2.INPAINT_NS)).astype(np.float32)
    # Nearest visible pixel indices. Reflect in the contour normal for texture.
    dist, labels = cv2.distanceTransformWithLabels(hole, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.indices(hole.shape, dtype=np.int32)
    known = hole == 0
    sy = yy[known][labels - 1]
    sx = xx[known][labels - 1]
    ry = np.clip(2 * sy - yy, 0, h - 1)
    rx = np.clip(2 * sx - xx, 0, w - 1)
    valid = known[ry, rx]
    fill = rgb[ry, rx].astype(np.float32)
    original = rgb.astype(np.float32)
    # Preserve exact exterior detail and avoid sampling a second strand.
    guide = np.where(valid[..., None], fill, original[sy, sx])
    amount = 1 - smooth(dist, 5 * pad, 10 * pad)
    amount = np.where(valid, amount, 0.25 * amount)
    plate = low + (guide - low) * amount[..., None]
    plate[known] = original[known]
    return plate


def split_layer(rgb, mask, unit, *, fringe=False):
    """Use residual premultiplied color. A zero shift reconstructs the unfiltered source."""
    pad = max(2, round(2.2 * unit)) if not fringe else max(4, round(5 * unit))
    plate = restore_border(rgb, mask, pad)
    opacity = blur(cv2.dilate(mask, kernel(max(1, unit))).astype(np.float32), max(0.40, 0.60 * unit))
    opacity[mask > 0] = 1
    band = smooth(opacity, 0.02, 0.7)
    if fringe:
        # Project the observed edge colour onto the interval between the
        # estimated background and the nearest interior pigment. Transfer the
        # matching pigment while leaving uncorrelated background texture behind.
        core = cv2.erode(mask, kernel(max(1, 1.6 * unit)))
        if core.any():
            _, ids = cv2.distanceTransformWithLabels(1 - core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ring = (mask == 0) & (cv2.dilate(mask, kernel(pad - 1)) != 0)
            fg = rgb[core > 0][ids[ring] - 1].astype(np.float32) - plate[ring]
            tint = rgb[ring].astype(np.float32) - plate[ring]
            dot = (fg * tint).sum(1)
            power = (fg * fg).sum(1)
            match = dot / np.sqrt(1 + power * (tint * tint).sum(1))
            amount = (dot / np.maximum(power, 1)).clip(0, 1)
            keep = smooth(match, 0.35, 0.77) * smooth(power, 256, 2025)
            opacity[ring] = np.maximum(opacity[ring], keep * amount)
            band[ring] = np.maximum(band[ring], keep)
    background = rgb + (plate - rgb) * band[..., None]
    residual = rgb - background * (1 - opacity[..., None])
    return background, np.dstack((residual, opacity))


def soft_guard(detected, unit):
    expanded = cv2.dilate(detected, kernel(max(1, 1.5 * unit)))
    return np.maximum(expanded, blur(expanded.astype(np.float32), max(0.6, 3.0 * unit)))


class Scene(Loop):
    """All frames can be evaluated in any order, including at the loop seam."""

    def __init__(self, image, strength, name, guard):
        if not 0 <= strength <= 2:
            raise ValueError("strength must be in [0, 2]")
        self.image = image
        self.strength = float(strength)
        self.name = name
        h, w = image.shape[:2]
        self.h, self.w = h, w
        self.unit = min(h, w) / 640
        self.y, self.x = np.indices((h, w), dtype=np.float32)
        self.guard = np.clip(guard, 0, 1).astype(np.float32)
        self.control = np.zeros((h, w), np.float32)
        self.matte = None
        self.cutout = None
        self.extra = {}
        self.info = {}
        self.steering = None
        self.preview = None

    def steer(self, dx, dy, amount):
        """Project part of the free movement onto a confident, unoriented local axis."""
        if self.steering is None:
            return dx, dy
        # The tensor below is 2*vv' - I. No choice of a forward sign is needed.
        a, b, gain = self.steering
        return (dx + amount * ((a - gain) * dx + b * dy), dy + amount * (b * dx - (a + gain) * dy))

    def frame(self, t):
        if not np.isfinite(t):
            raise ValueError("Expected finite time")
        if not self.strength:
            return (self.image if self.preview is None else self.preview).copy()
        p = t % 1.0
        rgb = self.draw(p, tau * p)
        if self.guard.any():
            rgb += (self.image - rgb) * self.guard[..., None]
        if self.preview is not None:
            rgb = cv2.resize(rgb, self.preview.shape[:2][::-1], interpolation=cv2.INTER_AREA)
        return np.rint(rgb).clip(0, 255).astype(np.uint8)
