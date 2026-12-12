"""Transport a continuous printed design across changes of palette."""

import cv2
import numpy as np

from ..studio.core import Scene, advect, kernel, patch, smooth


def division(image, axis):
    # Count long, abrupt changes in color, avoiding isolated strokes and margins.
    line = np.max(np.abs(np.diff(image, axis=axis)), axis=2) > 15
    profile = line.mean(axis=1 - axis)
    if not profile.size:
        return 0
    i = int(profile.argmax()) + 1
    return i if profile[i - 1] > 0.48 and 0.13 < i / image.shape[axis] < 0.87 else 0


def swatch(image):
    """Fit a background and a pigment. Discard lettering in a different color."""
    pixels = image[::2, ::2].reshape(-1, 3).astype(np.float32)
    paper = np.median(pixels, axis=0)
    delta = pixels - paper
    radius = np.linalg.norm(delta, axis=1)
    painted = radius > 28
    if np.mean(radius < 13) < 0.56 or painted.mean() < 0.027:
        return None
    delta = delta[painted]
    unit = delta / radius[painted, None]
    axis = np.median(unit, axis=0)
    axis /= max(np.linalg.norm(axis), 1e-4)
    same = unit @ axis > 0.84
    if same.mean() < 0.54:
        return None
    samples = delta[same]
    depth = samples @ axis
    ink = np.median(samples[depth >= np.median(depth) - 1], axis=0)
    if np.linalg.norm(ink) < 36:
        return None
    coverage = (delta @ ink / (ink @ ink)).clip(0, 1)
    error = np.linalg.norm(delta - coverage[:, None] * ink, axis=1)
    if (
        np.mean(error < 23) < 0.56
        or np.mean(np.linalg.norm(delta - ink, axis=1) < 21) < 0.29
    ):
        return None
    return paper, ink


def separate(image):
    h, w = image.shape[:2]
    source = image.astype(np.int16)
    sy, sx = division(source, 0), division(source, 1)
    if not sy and not sx:
        return None
    panels = []
    for top, bottom in ((0, sy), (sy, h)):
        for left, right in ((0, sx), (sx, w)):
            if top == bottom or left == right:
                continue
            region = np.s_[top:bottom, left:right]
            colors = swatch(image[region])
            if colors is None:
                return None
            panels.append((region, *colors))
    if np.linalg.norm(np.ptp([p for _, p, _ in panels], axis=0)) < 35:
        return None

    alpha = np.zeros((h, w), np.float32)
    paper = np.empty((h, w, 3), np.float32)
    ink = np.empty_like(paper)
    for region, bg, color in panels:
        d = image[region] - bg
        a = (d * color).sum(axis=2) / (color @ color)
        error = np.linalg.norm(d - a.clip(0, 1)[..., None] * color, axis=2)
        # Luma often has more detail than chroma after subsampling in JPEG.
        light = color @ np.array([0.299, 0.587, 0.114], np.float32)
        if abs(light) > 0.39 * np.linalg.norm(color):
            a = cv2.cvtColor(d, cv2.COLOR_RGB2GRAY) / light
        alpha[region] = (
            a.clip(0, 1) * (1 - smooth(error, 27, 51)) * smooth(a, 0.02, 0.16)
        )
        paper[region], ink[region] = bg, color

    # A title above a photograph may look like a second panel, but no
    # drawing continues across the divide. Check *both* sides for ink.
    for field, cut in ((alpha, sy), (alpha.T, sx)):
        if not cut:
            continue
        if not 3 <= cut <= len(field) - 3:
            return None
        a, b = field[cut - 2], field[cut + 1]
        if np.mean(np.minimum(a, b)) < max(0.025, 0.35 * np.mean(np.maximum(a, b))):
            return None
        # Suppress ringing at the color transition without pinning the ink.
        field[cut - 1] = (2 * a + b) / 3
        field[cut] = (a + 2 * b) / 3
    error = np.linalg.norm(image - (paper + alpha[..., None] * ink), axis=2)
    other = cv2.morphologyEx(np.uint8(error > 46), cv2.MORPH_OPEN, kernel(1))
    return alpha, paper, ink, cv2.dilate(other, kernel(2)).astype(np.float32)


def screened_ink(image):
    """Separate pigment behind a regular screen of opaque dark lines."""
    low = image.max(2)
    for axis in (0, 1):
        # A painted shape can cross some bars. Require near-opaque strokes
        # that already span most of the image and regularly expose white paper.
        profile = (low < 56).mean(1 - axis)
        dark = profile > 0.84
        if dark.mean() < 0.12 or dark.mean() > 0.60:
            continue
        gaps = np.diff(np.flatnonzero(dark[1:] & ~dark[:-1]))
        if len(gaps) < 7:
            continue
        period = np.median(gaps)
        if period < 4 or (np.abs(gaps - period) <= 1).mean() < 0.88:
            continue

        src = image.swapaxes(0, axis)
        white = np.percentile(src.max(2), 84, axis=1).astype(np.float32) / 255
        visible = white > 0.82
        if visible.mean() < 0.24:
            continue
        ink = src[visible]
        if np.mean((ink.max(2) - ink.min(2)) > 41) < 0.025:
            continue

        # Interpolate only through the narrow gaps. Normalize translucent
        # boundary rows before moving the pigment, then reapply the screen.
        idx = np.arange(len(white))
        left = np.maximum.accumulate(np.where(visible, idx, -1))
        right = np.minimum.accumulate(np.where(visible, idx, len(idx))[::-1])[::-1]
        left = np.where(left < 0, right, left)
        right = np.where(right == len(idx), left, right)
        t = ((idx - left) / np.maximum(right - left, 1)).astype(np.float32)[:, None, None]
        color = np.minimum(src / white.clip(0.1)[:, None, None], 255)
        texture = color[left] * (1 - t) + color[right] * t
        # Protect straight dividers perpendicular to the stripes, e.g. the
        # cut between two panels. Keep soft clearance on both sides.
        line = np.max(np.abs(np.diff(texture, axis=1)), axis=2) > 37
        hard = (line.mean(0) > 0.32).astype(np.float32)
        guard = np.broadcast_to(np.r_[hard, np.float32(0)], src.shape[:2])
        guard = np.ascontiguousarray(guard.swapaxes(0, axis))
        gate = np.where(dark, 0, white)
        gain = gate[None, :, None] if axis else gate[:, None, None]
        surface = np.ascontiguousarray(texture.swapaxes(0, axis))
        return surface, image - gain * surface, gain, guard
    return None


def print_motion(layer, x, y, dx, dy, strength):
    alpha, paper, ink, _ = layer
    shifted = advect(alpha, x, y, dx, dy, strength)
    if shifted.ndim == 2:
        shifted = shifted[..., None]
    return paper + shifted * ink


class SwayingPrint(Scene):
    """Animate the common silhouette. Fine hanging lines trail the upper mass."""

    def __init__(self, s, strength, layer):
        super().__init__(
            s.image, strength, "swaying-print", np.maximum(layer[-1], s.guard)
        )
        alpha = layer[0]
        self.layer = layer
        space = cv2.distanceTransform(np.uint8(self.guard < 0.5), cv2.DIST_L2, 5)
        free = smooth(space, 0, max(3, (16 + 8 * strength) * self.unit))
        self.control = free * alpha
        self.matte = alpha
        self.size = (max(16, self.w // 4), max(16, self.h // 4))
        v, u = np.indices(self.size[::-1], np.float32)
        self.v = v / self.size[1]
        self.u = u / self.size[0] - np.average(self.x, weights=alpha) / self.w
        self.trail = smooth(self.v, 0.20, 0.90)
        # Keep strokes that run out of the picture from reflecting at the edge.
        self.gain_x = free * smooth(
            np.minimum(self.x, self.w - 1 - self.x), 0, 32 * self.unit
        )
        self.gain_y = free * smooth(
            np.minimum(self.y, self.h - 1 - self.y), 0, 32 * self.unit
        )

    def draw(self, p, a):
        t, u, v = self.trail, self.u, self.v
        dx = (
            4.2 * np.sin(a + 0.65 - 1.6 * v)
            + 17 * t * np.sin(2 * a - 4.65 * v + 4.1 * u)
            - 16 * u * (1 - t) * np.cos(2 * a + 1.1 * v)
        )
        dy = (
            -6.3 * np.sin(2 * a - 1.8 * v)
            + 2.9 * np.cos(a + 0.05 + 1.2 * u)
            + 2 * t * np.sin(2 * a - 3 * v + 5 * u)
        )
        scale = self.strength * self.unit
        dx = patch((self.w, self.h), dx * scale) * self.gain_x
        dy = patch((self.w, self.h), dy * scale) * self.gain_y
        return print_motion(self.layer, self.x, self.y, dx, dy, self.strength)
