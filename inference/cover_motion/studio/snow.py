"""Layered snowfall from perspective, with separate drift and visibility for each flake."""

from math import tau

import numpy as np

from ..planner import blur
from .core import Scene, remap, smooth


class SnowScene(Scene):
    def __init__(self, s, strength):
        super().__init__(s.image, strength, "snowfall", s.guard)
        u = self.unit
        x, y = self.x / self.w, self.y / self.h
        self.depth = s.depth if s.depth is not None else 0.48 * y
        # Stationary ground and warm human silhouettes set a reference for the falling flakes.
        branches = smooth(s.field("foliage"), 0.11, 0.58)
        anchor = np.maximum(s.field("figure"), s.field("building"))
        self.wind = (
            branches
            * (1 - smooth(y, 0.32, 0.84))
            * (1 - smooth(anchor, 0.06, 0.30))
            * (0.48 + 0.68 * s.motion)
        )
        self.wind = blur(self.wind, max(0.8, 6 * u))
        self.phase = tau * (x * 1.73 - y * 0.85)
        self.wash = 0.44 * s.color + 0.15
        self.control = np.maximum(self.wind, self.wash * 0.55)
        self.extra = {"branches": self.wind}
        # A flake can start halfway down the frame. It fades at both ends of its path.
        rng = np.random.default_rng(712)
        count = round(290 * self.w * self.h / (640 * u) ** 2)
        z = rng.uniform(0.07, 1.0, count)
        self.proximity = z.astype(np.float32)
        self.seed = rng.random(count)
        self.phase_x = rng.uniform(0, tau, count)
        self.px = rng.uniform(-0.1, 1.2, count) * self.w
        self.cy = rng.uniform(-0.16, 1.12, count) * self.h
        self.travel = (0.26 + 0.96 * z) * rng.uniform(0.82, 1.22, count) * self.h
        self.size = u * (0.76 + 2.5 * z**3) * rng.uniform(0.65, 1.23, count)
        self.opacity = (0.52 + 0.42 * z) * rng.uniform(0.66, 1, count)
        self.high_key = self.image.mean() > 181
        self.color = np.array([241, 246, 255], np.float32)
        self.info = {"flakes": int(count)}
        self.pad = max(3, round(7 * u))
        self.pos = np.arange(-self.pad, self.pad + 1, dtype=np.float32)

    def draw(self, p, angle):
        u = self.unit * self.strength
        wave = np.sin(self.phase - angle) + 0.5 * np.sin(self.phase * 2.15 - 2 * angle)
        bg = remap(
            self.image,
            self.x - u * 2.68 * self.wind * wave,
            self.y - u * 0.86 * self.wind * np.cos(self.phase - angle),
        )
        rgb = bg.astype(np.float32)
        rgb += (self.color - rgb) * (self.strength * 0.19 * self.wash * (1 + np.sin(self.phase + angle)))[
            ..., None
        ]
        age = (p + self.seed) % 1
        sway = self.phase_x + age * tau
        x = self.px + self.travel * (-0.17 * age + 0.036 * np.sin(sway) + 0.011 * np.cos(sway * 2.1))
        y = self.cy + self.travel * (age - 0.50 + 0.013 * np.cos(sway * 1.4))
        margin = self.pad
        valid = np.flatnonzero(
            (x >= -margin) & (y >= -margin) & (x < self.w + margin) & (y < self.h + margin)
        )
        if not len(valid):
            return rgb
        x, y = x[valid], y[valid]
        age = age[valid]
        radius = self.size[valid].astype(np.float32)
        xi = np.rint(x).astype(np.int32)
        yi = np.rint(y).astype(np.int32)
        op = self.opacity[valid] * smooth(age, 0, 0.11) * (1 - smooth(age, 0.87, 1))
        v = self.pos
        dx = v[None, :] + (xi - x).astype(np.float32)[:, None]
        dy = v[None, :] + (yi - y).astype(np.float32)[:, None]
        length = (dx[:, None, :] + dy[:, :, None] * 0.13) ** 2 + 0.77 * dy[:, :, None] ** 2
        length /= np.maximum(0.39, radius[:, None, None]) ** 2
        core = np.exp(-1.4 * length)
        # A cool edge keeps pale flakes visible against sunlit snow.
        if self.high_key:
            edge = np.exp(-0.64 * length)
        for i in range(len(valid)):
            r = margin
            x0, y0 = xi[i] - r, yi[i] - r
            left, top = max(0, x0), max(0, y0)
            right, bottom = min(self.w, xi[i] + r + 1), min(self.h, yi[i] + r + 1)
            if right <= left or bottom <= top:
                continue
            dst = (slice(top, bottom), slice(left, right))
            src = (i, slice(top - y0, bottom - y0), slice(left - x0, right - x0))
            alpha = op[i] * self.strength * smooth(self.proximity[valid[i]] - self.depth[dst], -0.08, 0.12)
            opacity = core[src] * alpha
            part = rgb[dst]
            part += (self.color - part) * opacity.clip(0, 1)[..., None]
            if self.high_key:
                part -= (edge[src] * alpha)[..., None] * np.array([68.0, 46.0, 12.0], np.float32)
        return rgb
