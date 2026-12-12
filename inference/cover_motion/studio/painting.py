"""Light shafts, billowing dust, fine printed strokes and glints sampled from the source."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur
from .core import Scene, biggest, kernel, remap, smooth
from .flame import RisingNoise


def bright_opening(s):
    if s.peak("window") < 0.18:
        return
    source = s.field("window")
    value = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    mask = (source > 0.44 * s.peak("window")) & (value > 122)
    region = biggest(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel(9 * s.unit)))
    x, y, w, h = cv2.boundingRect(region)
    if 0.007 < region.mean() < 0.32 and min(w, h) > 60 * s.unit:
        return x, y, w, h


class ShaftScene(Scene):
    def __init__(self, s, strength, opening):
        super().__init__(s.image, strength, "window-light", s.guard)
        u = self.unit
        h, w = self.h, self.w
        x, y, cw, ch = opening
        self.info = {"window": opening}
        ox = x + cw * 0.5
        oy = y + ch * 0.71
        dr = 1 if ox < w * 0.5 else -1
        along = (self.x - ox) * dr
        depth = self.y - oy
        reach = smooth(along, -0.5 * cw, cw * 0.53) * (1 - smooth(along, 0.23 * w, 0.91 * w))
        self.beam = reach * np.exp(
            -(((depth - 0.44 * along) / (0.22 * ch + 0.25 * np.maximum(along, 0))) ** 2)
        )
        floor = smooth(s.field("sand"), 0.008, max(0.025, s.peak("sand") * 0.71))
        self.floor = (
            floor * smooth(self.y, oy, oy + ch * 0.65) * (1 - smooth(s.field("building"), 0.13, 0.34))
        )
        self.window = smooth(s.field("window"), 0.07, 0.35) * smooth(
            self.image.max(2).astype(np.float32), 102, 190
        )
        self.lanes = (depth - 0.40 * along) / (1 + 0.0028 * np.maximum(along, 0) / u) / u
        self.contours = tau * (self.x / w * 1.57 + self.y / h * 3.87)
        self.dust = RisingNoise((w, h), 17 * u, 74 * u, 418)
        self.light = np.array([1.0, 0.83, 0.64], np.float32)
        self.control = np.maximum.reduce([self.beam, self.floor, self.window])
        self.extra = {"shafts": self.beam, "footing": self.floor}
        rng = np.random.default_rng(195)
        self.motes = []
        for _ in range(105):
            start = rng.random()
            x0 = ox + dr * rng.uniform(-cw * 0.22, cw * 0.27)
            y0 = oy + rng.normal() * ch * 0.15
            d = rng.uniform(0.35, 0.91) * w
            self.motes.append(
                (
                    start,
                    x0,
                    y0,
                    d * dr,
                    d * rng.uniform(0.18, 0.62),
                    u * rng.uniform(0.6, 2.0),
                    rng.uniform(0, tau),
                )
            )

    def draw(self, p, angle):
        strength = self.strength
        wind = self.dust.at(1 - p).T
        dx = self.floor * (2.1 * np.sin(self.contours - angle) + 0.88 * wind)
        dy = self.floor * (1.18 * np.cos(0.53 * self.contours - 2 * angle) + 0.37 * wind)
        u = self.unit * strength
        rgb = remap(self.image, self.x - dx * u, self.y - dy * u).astype(np.float32)
        phase = self.lanes * 0.055 + 0.56 * sin(angle) + wind * 0.135
        rays = 0.34 * np.sin(phase) + 0.19 * np.cos(phase * 3.26) + 0.18 * np.sin(phase * 4.42)
        shade = (sin(angle) * 0.13 + 0.07 * sin(3 * angle - 0.3)) * self.window
        shade += self.floor * (0.10 * np.cos(angle + 0.38 * self.contours) + 0.047 * wind)
        rgb *= (1 + strength * shade)[..., None]
        volume = self.beam * (29 + 15 * wind + 36 * rays + 15 * sin(angle))
        rgb += strength * volume[..., None] * self.light
        for offset, x0, y0, step, d, r, phi in self.motes:
            t = (p - offset) % 1
            x = x0 + t * step
            y = y0 + t * d + self.unit * (13 * sin(2 * angle + phi) + 6 * cos(3 * angle - phi))
            ix, iy = round(x), round(y)
            size = max(2, round(2 * r))
            if size <= ix < self.w - size and size <= iy < self.h - size:
                a = smooth(t, 0, 0.18) * (1 - smooth(t, 0.46, 1)) * (0.23 + self.beam[iy, ix])
                span = np.arange(-size, size + 1, dtype=np.float32)
                dx = span[None, :] + ix - x
                dy = span[:, None] + iy - y
                mote = np.exp(-(dx * dx + dy * dy) / max(0.45, r * r))
                rgb[iy - size : iy + size + 1, ix - size : ix + size + 1] += (
                    self.light * (mote * 116 * a * strength)[..., None]
                )
        return rgb


class QuillScene(Scene):
    """Find the narrow end of a pale feather and let the printed curls flex about the grip."""

    def __init__(self, s, strength):
        super().__init__(s.image, strength, "feather", s.guard)
        score = s.field("feather")
        region = biggest(score > 0.52 * s.peak("feather"))
        _x0, y0, w, h = cv2.boundingRect(region)
        f = self.image.astype(np.float32)
        white = (f.mean(2) > 159) & (np.ptp(f, 2) < 85)
        packed = white & (region != 0)
        yy, xx = np.nonzero(packed if packed.any() else region)
        left, right = np.percentile(xx, [12, 88])
        # The taper tends to be at the lower end of the drawing.
        start = xx < left
        finish = xx > right
        side = (
            1.0 if not start.any() or not finish.any() or np.mean(yy[start]) > np.mean(yy[finish]) else -1.0
        )
        grip = xx <= left if side > 0 else xx >= right
        cx = float(np.mean(xx[grip])) - 0.20 * w * side
        cy = float(np.mean(yy[grip])) + 0.17 * h
        u = self.unit
        extent = max(1.0, float(w))
        self.dx = self.x - cx
        self.dy = self.y - cy
        length = self.dx * side / extent
        support = cv2.dilate(region, kernel(19 * u)).astype(np.float32)
        self.control = blur(support, max(1.0, 21 * u)) * smooth(length, -0.05, 0.70)
        self.control *= 1 - self.guard
        self.control *= 1 - smooth(self.y, y0 + 1.08 * h, y0 + 1.48 * h)
        self.grip = np.exp(-((self.dx / w) ** 2 + (self.dy / h) ** 2) * 8)
        if self.guard.any():
            # Backward sampling outside a caption can still pick up a second
            # copy of its ink. Keep the entire stroke within its free distance.
            free = cv2.distanceTransform(np.uint8(self.guard < 0.1), cv2.DIST_L2, 5)
            reach = strength * (0.052 * np.hypot(self.dx, self.dy) + 3.25 * u)
            limit = smooth((free - 1) / np.maximum(1.0, 1.65 * reach))
            self.control *= limit
            self.grip *= limit
        self.phase = length * tau * 0.82 + self.dy / h
        self.edge = smooth(f.mean(2), 118, 179) * self.control
        self.info = {"pivot": [round(cx), round(cy)]}
        self.matte = region

    def draw(self, p, angle):
        theta = 0.039 * sin(angle - 0.14) + 0.013 * np.sin(self.phase - 2 * angle)
        flick = self.grip * self.unit
        dx = self.strength * (-self.dy * theta * self.control + 2.65 * flick * sin(2 * angle))
        dy = self.strength * (self.dx * theta * self.control + 1.84 * flick * cos(3 * angle))
        rgb = remap(self.image, self.x - dx, self.y - dy).astype(np.float32)
        gleam = self.edge * np.exp(3.5 * (np.cos(self.phase - angle) - 1))
        rgb += self.strength * gleam[..., None] * np.array([32, 19, 6], np.float32)
        return rgb


def printed_dots(stats, keep, shape):
    """Exclude evenly spaced, same-size marks in a corner of the sleeve."""
    height, width = shape
    x, y, w, h, _ = stats.T
    edge = (x + w < 0.30 * width) | (x > 0.70 * width)
    fixed = np.zeros_like(keep)
    for rim in (y + h < 0.18 * height, y > 0.82 * height):
        candidates = np.flatnonzero(keep & edge & rim)
        order = candidates[np.argsort(x[candidates])]
        for i in range(len(order) - 2):
            ids = order[i : i + 3]
            dx = np.diff(x[ids])
            scale = np.median(w[ids])
            if not (0.85 * scale < min(dx) and max(dx) < 2.1 * scale):
                continue
            if max(np.ptp(f[ids]) for f in (y, w, h)) <= max(1, 0.16 * scale) and np.ptp(dx) <= max(
                1, 0.12 * scale
            ):
                fixed[ids] = True
    return fixed


def speckle_mask(s):
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel(max(2, s.unit * 13)))
    distance = cv2.distanceTransform((s.guard < 0.12).astype(np.uint8), cv2.DIST_L2, 5)
    a = (top > 48) & (distance > 26 * s.unit) & (gray > 136)
    _n, labels, stats, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8))
    x, y, w, h, area = stats.T
    keep = (area > max(2, 22 * s.unit**2)) & (area < 510 * s.unit**2) & (w < 1.75 * h) & (h < 1.75 * w)
    keep &= (area > 0.49 * w * h) & (x > 5 * s.unit) & (x + w < gray.shape[1] - 5 * s.unit)
    row = (gray.min(1) > 220).astype(np.uint8)
    close = cv2.dilate(row[:, None], np.ones((max(1, round(s.unit * 29)), 1), np.uint8))
    keep &= close[np.maximum(y, 0), 0] == 0
    keep[0] = False
    keep &= ~printed_dots(stats, keep, gray.shape)
    return keep[labels].astype(np.uint8)


class GlintScene(Scene):
    """Move existing points of light once, and preserve the original outlines elsewhere."""

    def __init__(self, s, strength, mask):
        super().__init__(s.image, strength, "floating-lights", s.guard)
        u = s.unit
        area = cv2.dilate(mask, kernel(max(1, 4 * u)))
        patch = cv2.inpaint(self.image, area, 3, cv2.INPAINT_NS)
        glow = (self.image.astype(np.float32) - patch).clip(0, 255)
        self.glow = glow * blur(area.astype(np.float32), max(0.6, 1.9 * u))[..., None]
        self.plate = self.image - self.glow
        self.phase = tau * (1.14 * self.x / self.w + 0.49 * self.y / self.h)
        self.sweep = tau * (2.25 * self.y / self.h - 0.21 * self.x / self.w)
        paper = (self.image.min(axis=2) > 232).mean(1) > 0.83
        visible = blur((~paper).astype(np.float32)[:, None], 2 * u)
        distance = cv2.distanceTransform((self.guard < 0.16).astype(np.uint8), cv2.DIST_L2, 5)
        self.lit = (0.06 + 0.64 * s.color + 0.18 * s.motion) * smooth(distance, 0, 49 * u) * visible
        self.control = np.maximum(self.lit * 0.77, area)
        self.matte = area
        self.info = {"lights": int(cv2.connectedComponents(mask)[0] - 1)}

    def draw(self, p, angle):
        u = self.unit * self.strength
        dx = u * (9.4 * np.sin(self.phase + angle) + 3.0 * np.sin(2 * angle + self.sweep))
        dy = u * (12.3 * np.cos(self.sweep - angle) + 4.54 * np.sin(2 * angle + self.phase))
        lights = remap(self.glow, self.x - dx, self.y - dy, clear=True)
        light = 0.094 * np.sin(self.phase + angle) + 0.17 * np.cos(self.sweep - 2 * angle)
        rgb = self.plate * (1 + self.strength * (self.lit * light)[..., None])
        rgb += lights * (1 + self.strength * 0.38 * np.sin(self.phase + 2 * angle))[..., None]
        rgb += (self.lit * 8 * np.sin(self.sweep - angle) * self.strength)[..., None]
        return rgb
