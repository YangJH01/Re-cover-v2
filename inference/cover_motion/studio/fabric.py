"""Fabric waves anchored at a detected straight edge, with or without a visible pole."""

from math import tau

import cv2
import numpy as np

from ..planner import isolate, peak
from .core import Scene, biggest, kernel, remap, smooth, split_layer


def banner(s):
    support = 0.81 * s.maps["flag"] + 0.31 * s.maps["fabric"]
    if np.percentile(support, 10) > 0.22 * peak(support) and s.peak("sky") < 0.23:
        return np.ones(s.image.shape[:2], np.uint8)
    mask = isolate(s.image, support, wide=True)
    if mask is None:
        return
    main = biggest(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel(max(2, 5 * s.unit))))
    # Reconstruct thin tips from the original segment after suppressing the pole.
    main |= mask & cv2.dilate(main, kernel(max(3, 18 * s.unit)))
    # An emblem has different colours from its field but belongs to the same cloth.
    edges = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not edges:
        return
    cv2.drawContours(main, edges, -1, 1, cv2.FILLED)
    return main


def poles(s, mask):
    h = mask.shape[0]
    _, _, span, _ = cv2.boundingRect(mask)
    line = s.image
    edge = cv2.Canny(cv2.cvtColor(line, cv2.COLOR_RGB2GRAY), 65, 135)
    lines = cv2.HoughLinesP(
        edge,
        1,
        np.pi / 360,
        threshold=max(20, round(0.16 * h)),
        minLineLength=0.24 * h,
        maxLineGap=max(3, round(0.019 * h)),
    )
    if lines is None:
        return []
    y, x = np.nonzero(mask)
    stride = max(1, len(y) // 2048)
    y, x = y[::stride], x[::stride]
    choices = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4)[:100].tolist():
        dy = y2 - y1
        if abs(dy) < 0.24 * h or abs(x2 - x1) > 0.54 * abs(dy):
            continue
        k = (x2 - x1) / dy
        b = x1 - k * y1
        ref = x - (k * y + b)
        pos, neg = np.percentile(ref, [1, 99])
        gap = min(abs(pos), abs(neg))
        if gap > 0.085 * span:
            continue
        side = 1 if abs(pos) < abs(neg) else -1
        score = abs(dy) - gap * 1.8
        choices.append((score, side, k, b))
    return sorted(choices, reverse=True)


class FabricScene(Scene):
    def __init__(self, s, strength, cloth):
        # A close-up can fill the frame. Avoid inventing an edge where the scene is cropped.
        full = bool(cloth.all())
        super().__init__(s.image, strength, "wind-fabric", s.guard)
        self.matte = None if full else cloth
        self.cutout = self.matte
        if not full:
            self.plate, self.rgba = split_layer(self.image, cloth, self.unit, fringe=True)
            x0, y0, width, height = cv2.boundingRect(cloth)
            lines = poles(s, cloth)
        else:
            x0, y0, width, height = 0, 0, self.w, self.h
            lines = []
        if lines:
            _, side, slope, intercept = lines[0]
            axis = intercept + slope * self.y
        else:
            side = 1
            axis = x0
        self.side = side
        x = (self.x - axis) * side / width
        y = (self.y - y0) / height
        self.a = tau * (1.10 * x - 0.11 * y)
        self.b = tau * (1.93 * x + 0.31 * y)
        self.c = tau * (0.30 * x + 0.14 * y)
        falloff = 0.15 + 0.81 * smooth(x, -0.08, 0.85) if full else smooth(x, 0.015, 1) ** 0.66
        self.amp = strength * falloff * (0.81 + 0.23 * s.motion)
        self.scale = min(0.052 * height, 0.048 * width)
        self.channel = np.ones_like(self.x)
        if full:
            self.channel = smooth(np.minimum(y, 1 - y), 0, 0.18)
        self.control = falloff if full else falloff * cloth
        self.info = {"anchor": ("left" if side > 0 else "right") if lines else None, "fills_frame": full}

    def draw(self, p, angle):
        q = self.a - 2 * angle
        v = self.b - 3 * angle
        amp = self.amp * self.scale
        dx = amp * self.side * (0.37 * np.cos(q) + 0.17 * np.cos(v))
        dy = amp * (1.04 * np.sin(q) + 0.32 * np.sin(v) + 0.36 * np.sin(self.c - angle))
        dx, dy = self.steer(dx, dy, 0.08)
        sx = self.x - dx
        sy = self.y - dy * self.channel
        shade = 1 + self.amp * (0.127 * np.cos(q - 0.33) + 0.055 * np.cos(v - 0.84))
        if self.matte is None:
            rgb = remap(self.image, sx, sy).astype(np.float32)
            return rgb * shade[..., None]
        fg = remap(self.rgba, sx, sy)
        return self.plate * (1 - fg[:, :, 3:]) + fg[:, :, :3] * shade[..., None]
