"""Falling streaks, individual impacts and drifting low fog on a printed seascape."""

from math import cos, pi, sin

import cv2
import numpy as np

from ..studio.ambient import print_strokes
from ..studio.core import patch, smooth
from ..studio.water import TideScene
from .weather import noise, translate


def sheet(height, width, density, reach, drift, rng):
    surface = np.zeros((height, width), np.float32)
    for _ in range(density):
        x, y = rng.integers(0, [width, height])
        length = round(reach * rng.uniform(0.52, 1.28))
        value = float(rng.uniform(0.18, 0.74))
        for row in [y, y - height]:
            if row + length < 0:
                continue
            cv2.line(
                surface,
                (int(x), int(row)),
                (int(x + drift * length), int(row + length)),
                value,
                1,
            )
    return cv2.GaussianBlur(surface, (3, 3), 0.57).T.copy()


class Shower(TideScene):
    def __init__(self, s, strength):
        super().__init__(s, strength)
        self.name = "rain-shore"
        self.guard = print_strokes(s)
        self.amp *= 0.72
        self.cloud *= 0.44
        u = self.unit
        rng = np.random.default_rng(84)
        self.rain = [
            (sheet(self.h, self.w, n, max(3, len_px * u), -0.096, rng), speed, power)
            for n, len_px, speed, power in ((1400, 10, 4, 0.8), (342, 21, 7, 1.1))
        ]
        self.fog = noise((self.w // 2, self.h // 2), 691, (3, 6), 4)
        self.gust = noise((self.w // 2, self.h // 2), 74, (7, 4), 3)
        self.range = (1 - smooth(self.y / self.h, 0.60, 1)) * (0.25 + 0.75 * smooth(self.y / self.h, 0, 0.23))
        self.spray = []
        surface = self.water > 0.58
        ys, xs = np.nonzero(surface)
        if len(ys):
            for i in rng.choice(len(ys), min(len(ys), 62), replace=False):
                self.spray.append((int(xs[i]), int(ys[i]), rng.uniform(), rng.uniform(0.7, 1.38) * u))
        self.back_tint = np.percentile(s.image.reshape(-1, 3), 91, axis=0).astype(np.float32)
        self.control = np.maximum(self.control, self.range * 0.6) * (1 - self.guard)
        self.extra["rain"] = self.range
        self.info["impact_count"] = len(self.spray)

    def draw(self, p, angle):
        rgb = super().draw(p, angle)
        fog = translate(self.fog, p)
        veil = patch((self.w, self.h), smooth(fog + 0.38 * self.gust * cos(angle), -1, 2)) * self.range
        rgb += (self.back_tint - rgb) * ((veil - 0.12) * 0.32 * self.strength)[..., None]
        streaks = 0
        for field, speed, weight in self.rain:
            streaks += translate(field, p * speed).T * weight
        bright = streaks * (0.42 + 0.58 * self.range) * self.strength
        rgb += (0.49 * (255 - rgb) + 22) * bright[..., None]
        for x, y, t, u in self.spray:
            age = (p * 3 + t) % 1
            if age > 0.29:
                continue
            life = age / 0.29
            extent = 1 + life**0.7 * 9 * u
            r = np.s_[max(0, y - 7) : y + 8, max(0, x - 22) : x + 23]
            distance = np.hypot(self.x[r] - x, (self.y[r] - y) * 3.5)
            flash = np.exp(-(((distance - extent) / max(1.0, 1.23 * u)) ** 2))
            rgb[r] += self.strength * flash[..., None] * sin(pi * life) * 34 * self.water[r][..., None]
        return rgb
