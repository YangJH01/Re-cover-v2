"""Reflections and texture attached to circular surfaces identified in the cover."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur
from .core import Scene, remap, smooth


def lenses(s, strength):
    eclipse = s.score("moon") > 0.23 and s.score("sun") > 0.31 and s.peak("sky") > 0.37
    repeated = s.score("sphere") > 0.51 and s.score("circle") > 0.42
    if not (eclipse or repeated):
        return None
    # The Hough vote threshold depends on resolution. Use a fixed detection scale.
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    size = tuple(round(n / s.unit) for n in gray.shape[::-1])
    small = cv2.resize(gray, size)
    found = cv2.HoughCircles(
        cv2.GaussianBlur(small, (5, 5), 1.8),
        cv2.HOUGH_GRADIENT,
        1.2,
        47,
        param1=88,
        param2=35,
        minRadius=19,
        maxRadius=81,
    )
    if found is None:
        return None
    circles = found[0] * s.unit
    if eclipse and len(circles) < 4:
        y, x = np.indices(gray.shape, np.float32)
        for cx, cy, r in circles:
            dist = np.hypot(x - cx, y - cy) / r
            center = gray[dist < 0.60]
            rim = gray[(dist > 0.87) & (dist < 1.29)]
            if len(center) and len(rim) and np.percentile(rim, 90) > max(np.median(center) + 61, 136):
                return EclipseScene(s, strength, cx, cy, r)
    if repeated and len(circles) > 10:
        radius = float(np.median(circles[:, 2]))
        group = circles[np.abs(circles[:, 2] / radius - 1) < 0.21]
        if len(group) > max(9, 0.52 * len(circles)):
            return Medallions(s, strength, group)
    return None


class Medallions(Scene):
    """Move specular highlights and turn the paint slightly, keeping the rims in place."""

    def __init__(self, s, strength, circles):
        super().__init__(s.image, strength, "medallions", s.guard)
        best = np.ones_like(self.x)
        self.phase = np.zeros_like(self.x)
        self.xrel = np.zeros_like(self.x)
        self.yrel = np.zeros_like(self.y)
        self.sweep = np.zeros_like(self.y)
        h, w = self.h, self.w
        for cx, cy, r in circles:
            row = slice(max(0, int(cy - r)), min(h, int(cy + r) + 1))
            col = slice(max(0, int(cx - r)), min(w, int(cx + r) + 1))
            roi = (row, col)
            dx = self.x[roi] - cx
            dy = self.y[roi] - cy
            dist = np.hypot(dx, dy) / r
            hit = dist < best[roi]
            best[roi][hit] = dist[hit]
            self.phase[roi][hit] = tau * (1.18 * cx / w - 0.73 * cy / h)
            self.xrel[roi][hit] = dx[hit]
            self.yrel[roi][hit] = dy[hit]
            self.sweep[roi][hit] = ((dx + dy * 0.52) / r)[hit]
        self.matte = (best < 0.89).astype(np.uint8)
        self.control = (1 - smooth(best, 0.68, 0.975)) * (1 - self.guard)
        self.energy = 0.48 + 0.49 * s.color
        self.rotate = self.control * (0.48 + 0.51 * s.motion)
        self.info = {"circles": len(circles)}

    def draw(self, p, angle):
        wave = self.phase - angle
        turn = self.strength * self.rotate * (0.14 * np.sin(wave) + 0.058 * np.sin(2 * angle + self.phase))
        a, b = np.cos(turn) - 1, np.sin(turn)
        rgb = remap(
            self.image, self.x + a * self.xrel + b * self.yrel, self.y - b * self.xrel + a * self.yrel
        ).astype(np.float32)
        reflect = np.exp(-4.1 * (self.sweep - 1.34 * np.sin(wave)) ** 2) * self.energy
        gain = self.strength * self.control
        rgb *= 1 + (gain * (0.17 * np.cos(2 * angle - self.phase) - 0.082))[..., None]
        rgb += (255 - rgb) * (gain * reflect * 0.41)[..., None]
        return rgb


class EclipseScene(Scene):
    """A moving corona around an opaque circular body, lighting the original highlights."""

    def __init__(self, s, strength, cx, cy, r):
        super().__init__(s.image, strength, "eclipse", s.guard)
        dx, dy = (self.x - cx) / r, (self.y - cy) / r
        radius = np.hypot(dx, dy)
        self.matte = (radius < 1).astype(np.uint8)
        self.nx = dx / np.maximum(radius, 0.001)
        self.ny = dy / np.maximum(radius, 0.001)
        self.ring = np.exp(-(((radius - 1.025) / 0.075) ** 2))
        self.halo = np.exp(-(((radius - 1.1) / 0.76) ** 2)) * smooth(radius, 0.71, 1.11)
        lum = self.image.mean(2, dtype=np.float32)
        self.lines = blur(smooth(lum, 132, 236), max(0.7, r * 0.11)) * (0.4 + 0.65 * s.color)
        self.vary = tau * self.y / self.h
        self.light = (1 - smooth(radius, 1.72, 6)) * smooth(radius, 0.86, 1.2)
        self.control = np.maximum.reduce([self.ring, self.halo, self.lines, 0.43 * self.light])
        self.tint = np.array([1.0, 0.73, 0.56], np.float32)
        self.info = {"radius": round(float(r), 2)}

    def draw(self, p, angle):
        ray = self.nx * cos(angle + 0.91) + self.ny * sin(angle + 0.91)
        sweep = np.exp(9.6 * (ray - 1))
        peak = np.exp(49 * (ray - 1))
        pulse = 0.48 + 0.34 * np.sin(self.vary - 2 * angle) + 0.18 * np.sin(3 * self.vary - 3 * angle)
        value = self.ring * (32 + 127 * sweep) + self.halo * (18 + 56 * sweep + 66 * peak)
        value += self.lines * (75 * pulse - 26) + self.light * 18 * np.sin(self.vary - angle)
        rgb = self.image.astype(np.float32)
        rgb *= 1 + (0.14 * self.strength * (pulse - 0.56) * self.light)[..., None]
        return rgb + (self.strength * value)[..., None] * self.tint
