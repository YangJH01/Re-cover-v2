"""Respect flat negative space and infer which contours of a printed motif can move."""

import math
from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur
from .core import Scene, advect, biggest, kernel, remap, smooth, split_layer
from .flame import RisingNoise


def paper_shape(s):
    h, w = s.image.shape[:2]
    u = s.unit
    f = s.image.astype(np.float32)
    lum = f.mean(2)
    paper = (lum > 214) & (np.ptp(f, 2) < 31)
    if paper.mean() < 0.39:
        return
    ink = ~paper
    mono = (np.ptp(f, 2) < 35).mean() > 0.93
    cc = biggest(cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, kernel(max(1, u * 4))))
    if not 0.04 <= cc.mean() < 0.98:
        return
    outline = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    poly = cv2.approxPolyDP(outline, max(w, h) * 0.012, True)
    return cc, mono, len(poly), paper.mean()


def emblem(s):
    f = s.image
    gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    blob = ((gray < 73) & (s.detected < 0.5)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(blob)
    h, w = gray.shape
    for i in np.argsort(-stats[1:, 4]) + 1:
        x, y, a, b, area = stats[i].tolist()
        if (
            0.007 < area / blob.size < 0.28
            and 0.33 < a / b < 1.58
            and area / (a * b) > 0.28
            and min(x, y, w - x - a, h - y - b) > 0.017 * min(w, h)
        ):
            mask = (labels == i).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel(max(1, s.unit * 2)))
            rim = (cv2.dilate(mask, kernel(5 * s.unit)) != 0) & (cv2.dilate(mask, kernel(2 * s.unit)) == 0)
            if rim.any() and np.median(np.ptp(f[rim], axis=1)) > 30:
                return mask, (x, y, a, b), np.median(f[rim], axis=0).astype(np.float32)


def find_sun(s):
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    # A large bright ground plane can be brighter than the disk in the sky.
    if s.peak("sky") > 0.4 and s.peak("sun") > 0.3:
        candidate = (
            (gray > 210) & (s.field("sky") > 0.30) & (s.field("sun") > 0.2) & (s.guard < 0.06)
        ).astype(np.uint8)
        clean = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel(max(1, s.unit * 2)))
        contours = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for line in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(line)
            if area < 0.0016 * gray.size:
                break
            (cx, cy), radius = cv2.minEnclosingCircle(line)
            if area > 0.87 * math.pi * radius**2 and 0.02 < radius / min(gray.shape) < 0.29:
                return cv2.drawContours(np.zeros_like(gray), [line], 0, 1, -1), (cx, cy, radius)
    m = (gray > max(135, float(np.percentile(gray, 66)))) & (s.guard < 0.1)
    mask = biggest(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, kernel(3 * s.unit)))
    if not 0.004 < mask.mean() < 0.20:
        return
    edges = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    (cx, cy), r = cv2.minEnclosingCircle(edges)
    if mask.sum() > 0.89 * math.pi * r * r:
        return mask, (cx, cy, r)


def paper_guard(s):
    """Protect ruled lines and nearby text even if a detector missed parts of a form."""
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    stroke = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, max(3, round(15 * s.unit))), np.uint8))
    dark = (stroke > 20).astype(np.uint8)
    vertical = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(3, round(0.43 * h)), 1), np.uint8))
    guard = s.guard.copy()
    # Widely letter-spaced microtype can fall below the word detector's threshold.
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 175).astype(np.uint8))
    left, top, width, height, area = stats.T
    u = s.unit
    narrow = (area > max(1, 5 * u * u)) & (height >= max(2, 3 * u)) & (height < 17 * u) & (width < 24 * u)
    margin = (top < 0.065 * h) | (top > 0.925 * h)
    candidates = np.flatnonzero(narrow & margin)
    keep = np.zeros(len(stats), bool)
    centers = top[candidates] + 0.5 * height[candidates]
    for cy in np.unique(np.rint(centers)):
        row = candidates[np.abs(centers - cy) < max(1, 1.8 * u)]
        if len(row) >= 5 and np.ptp(left[row]) > 0.20 * w:
            keep[row] = True
    if keep.any():
        letters = cv2.dilate(keep[labels].astype(np.float32), kernel(max(1, 2 * u)))
        guard = np.maximum(guard, letters)
    for col in np.flatnonzero((vertical > 0).mean(0) > 0.52):
        side = s.detected[:, col:]
        if 0.04 * w < col < 0.96 * w:
            if s.detected[:, :col].mean() > max(0.022, side.mean() * 1.85):
                guard[:, : col + 2] = 1.0
            elif side.mean() > max(0.022, s.detected[:, :col].mean() * 1.85):
                guard[:, col - 1 :] = 1.0
    return guard


class PaperScene(Scene):
    """Carry pigment along a geometric print, or flex irregular free ends about an inferred centre."""

    def __init__(self, s, strength, shape):
        mask, mono, vertices, paper = shape
        guard = paper_guard(s)
        h, w = mask.shape
        u = s.unit
        gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
        # A coarse distance field identifies the heavy central mass of a silhouette.
        filled = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel(9 * u))
        dist = cv2.distanceTransform(filled if not filled.all() else mask, cv2.DIST_L2, 5)
        self.defined = bool(paper > 0.56 and vertices <= 18 and mono)
        self.articulated = bool(mono and vertices > 25 and np.mean(gray < 90) > 0.16)
        kind = "ink-flex" if self.articulated else "texture-glide" if self.defined else "paper-motion"
        super().__init__(s.image, strength, kind, guard)
        x, y = self.x / w, self.y / h
        support = dist**2
        cx, cy = float((x * support).sum() / support.sum()), float((y * support).sum() / support.sum())
        self.xx = x - cx
        self.yy = y - cy
        self.matte = mask
        self.info = {"centroid": [round(cx, 3), round(cy, 3)], "outline_vertices": vertices}
        gap = cv2.distanceTransform((guard < 0.08).astype(np.uint8), cv2.DIST_L2, 5)
        taper = smooth(gap, 0, (23 + 16 * strength) * u)
        if self.defined:
            coverage = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            taper *= smooth(coverage, 0, u * 35)
            self.paint = smooth(coverage, 0, u * 8)
        elif self.articulated:
            taper *= smooth(np.hypot(self.xx, self.yy), 0.06, 0.40)
            taper *= 1 - 0.72 * smooth(dist, u * 26, u * 95)
            self.paint = smooth(165 - gray.astype(np.float32), 0, 95)
        else:
            self.paint = smooth(246 - gray.astype(np.float32), 3, 68)
            taper *= blur(cv2.dilate((self.paint > 0.38).astype(np.float32), kernel(10 * u)), u * 14)
        self.control = taper * (0.53 + 0.49 * blur(s.motion, max(1, 8 * u)))
        self.paint *= 1 - guard
        self.phase = tau * (1.03 * self.xx - 0.72 * self.yy)
        self.bend = tau * (0.86 * self.yy + 0.62 * self.xx)
        self.shimmer = tau * (0.72 * x - 0.34 * y)
        self.extra = {"pigment": self.paint}

    def draw(self, p, angle):
        u = self.unit * self.strength
        if self.articulated:
            # The thick torso remains still. Opposing sides of a split limb open and close.
            bend = (0.067 * sin(angle) + 0.029 * np.sin(2 * angle + self.bend)) * np.tanh(self.yy * 12)
            dx = self.control * (-self.yy * self.w * bend + 2.17 * np.sin(self.phase + angle))
            dy = self.control * (self.xx * self.h * bend + 3.87 * np.sin(2 * angle - self.bend))
            dx *= self.strength
            dy *= self.strength
        else:
            width = 7.35 if self.defined else 5.77
            dx = u * self.control * (width * np.sin(self.phase - angle) + 3.6 * np.cos(2 * angle - self.bend))
            dy = (
                u * self.control * (width * np.sin(self.bend - 2 * angle) + 3.25 * np.cos(self.phase + angle))
            )
            dx, dy = self.steer(dx, dy, 0.22)
        result = advect(self.image, self.x, self.y, dx, dy, self.strength).astype(np.float32)
        moving = remap(self.paint, self.x - dx, self.y - dy)
        power = moving * self.strength
        wave = np.cos(self.shimmer - angle)
        tint = np.cos(2.64 * self.phase - angle)
        pulse = np.exp(5.7 * (wave - 1))
        if self.defined:
            result *= 1 + (0.27 * wave * power)[..., None]
            result += np.array([28.0, 32.0, 43.0], np.float32) * (power * pulse)[..., None]
            result[:, :, 0] += power * tint * 11
        else:
            reach = 1.0 if self.articulated else 0.54
            result += (power * pulse * (0.54 + 0.46 * tint) * reach)[..., None] * np.array(
                [23.0, 25.0, 29.0], np.float32
            )
        return result


class OrbitScene(Scene):
    """A detached circular light travels in an arc over a fixed horizon."""

    def __init__(self, s, strength, shape):
        super().__init__(s.image, strength, "sky-disc", s.guard)
        mask, (self.cx, self.cy, self.radius) = shape
        self.matte = self.cutout = mask
        self.plate, self.rgba = split_layer(self.image, mask, self.unit, fringe=True)
        h, w = self.h, self.w
        r = self.radius
        self.rx = min(r * 0.93, 0.17 * w, max(0.0, min(self.cx, w - self.cx) - r) * 0.45)
        self.ry = min(0.62 * r, max(0.0, min(self.cy, h - self.cy) - r) * 0.4)
        dist = np.hypot(self.x - self.cx, self.y - self.cy)
        self.control = 1 - smooth(dist, 1.6 * r, 4.2 * r)
        # A sun bracketed by buildings cannot travel across their facades.
        # Keep its original rim and vary the surrounding light instead.
        near = (dist < r + np.hypot(self.rx, self.ry) * max(1, strength)) & (dist > r)
        self.obstructed = (
            s.peak("building") > 0.38 and near.any() and np.mean(s.field("building")[near] > 0.20) > 0.025
        )
        if self.obstructed:
            self.cutout = None
            self.spill = np.exp(-np.square(np.maximum(0, dist - r) / (r * 1.8)))
            # Even a coarse sky patch overlapping a dark building must
            # respect the measured high-contrast edge of its silhouette.
            transmission = smooth(self.image.max(2).astype(np.float32), 32, 142)
            self.air = smooth(s.field("sky"), 0.08, 0.55) * transmission
            self.tint = np.float32([1.0, 0.72, 0.36])
            self.info = {"source_radius": round(r, 1), "occluded": True}
            self.extra = {"sky_mask": self.air}
            return
        self.emission = None
        ring = self.image.mean(2, dtype=np.float32)
        inner = ring[(dist > 1.3 * r) & (dist < 1.9 * r)]
        outer = ring[(dist > 3.1 * r) & (dist < 3.9 * r)]
        if inner.size and outer.size and np.median(inner) > np.median(outer) + 12:
            # Transfer the diffuse halo with its emitter. Preserve the fine
            # grain of the sky when the light crosses the original position.
            spread = 1 - smooth(dist, 1.7 * r, 4 * r)
            reference = blur(self.image.astype(np.float32), max(1.0, 1.8 * self.unit))
            floor = np.median(self.image[(dist > 3.1 * r) & (dist < 3.9 * r)], axis=0).astype(np.float32)
            self.emission = (reference - floor).clip(0, 255) * spread[..., None]
            self.plate = self.image - self.emission
            self.cutout = None
        self.sky = (
            self.image.mean(2, dtype=np.float32) > self.plate[round(self.cy), round(self.cx)].mean() * 0.58
        )
        self.sky = blur(self.sky.astype(np.float32), max(0.6, 2 * self.unit))
        if s.peak("sky") > 0.4:
            self.sky *= smooth(s.field("sky"), 0.23, 0.61)
        self.info = {"source_radius": round(r, 1)}
        self.extra = {"sky_mask": self.sky}

    def draw(self, p, angle):
        scale = self.strength
        if self.obstructed:
            pulse = 0.50 + 0.35 * cos(angle) + 0.15 * cos(2 * angle - 0.35)
            rays = np.cos((self.y - self.cy) / (self.radius * 0.75) - 2 * angle)
            exposure = self.spill * (0.08 + 0.92 * self.air)
            light = scale * exposure * (0.44 * pulse + 0.07 * rays)
            rgb = self.image.astype(np.float32)
            rgb *= 1 - (0.18 * scale * (1 - pulse) * exposure)[..., None]
            return rgb + (255 - rgb) * light[..., None] * self.tint
        dx = self.rx * sin(angle) * scale
        dy = -self.ry * cos(angle) * scale
        light = 0.5 + 0.5 * cos(angle)
        sx, sy = self.x - dx, self.y - dy
        glow = np.exp(-((sx - self.cx) ** 2 + (sy - self.cy) ** 2) / (7.4 * self.radius**2))
        color = (light - 0.45) * scale
        sky = self.plate * (1 + 0.27 * color * self.sky[..., None])
        sky += (
            self.sky[..., None]
            * glow[..., None]
            * (11 + 24 * light)
            * scale
            * np.array([1.0, 0.72, 0.37], np.float32)
        )
        if self.emission is not None:
            return sky + remap(self.emission, sx, sy, clear=True) * (1 + 0.09 * color)
        fg = remap(self.rgba, sx, sy, clear=True)
        return sky * (1 - fg[:, :, 3:]) + fg[:, :, :3] * (1 + 0.12 * color)


class EmberMark(Scene):
    """A dark flame silhouette flexes above its fixed base in a printed design."""

    def __init__(self, s, strength, shape):
        super().__init__(s.image, strength, "ink-flame", s.guard)
        mask, (x, y, w, h), paper = shape
        u = self.unit
        self.matte = self.cutout = mask
        # On flat print a local estimate of the paper colour leaves no
        # stationary hatch marks underneath the pointed moving tips.
        opacity = blur(cv2.dilate(mask, kernel(max(1, u * 2))).astype(np.float32), max(0.5, u * 0.67))
        self.plate = self.image + (paper - self.image) * opacity[..., None]
        self.rgba = np.dstack([self.image * opacity[..., None], opacity])
        v = (self.y - y) / h
        self.lift = 1 - smooth(v, 0.03, 0.94)
        # Clamp at a surrounding outline without attaching it to the moving symbol.
        outline = (self.image.max(2) < 92) & (cv2.dilate(mask, kernel(max(2, u * 4))) == 0)
        free = cv2.distanceTransform((~outline).astype(np.uint8), cv2.DIST_L2, 5)
        self.lift *= smooth(free, 0, max(3.0, h * 0.16))
        self.amount = min(0.043 * h, 0.058 * w) * strength
        self.phase = tau * (0.82 * (self.x - x) / w + 0.96 * v)
        self.noise = RisingNoise((self.h // 2, self.w // 2), max(3, 11 * u), max(5, 23 * u), 724)
        self.control = mask * self.lift
        self.heat = blur(mask.astype(np.float32), max(1.0, 13 * u))
        self.info = {"extent": [x, y, w, h]}

    def draw(self, p, angle):
        noise = cv2.resize(self.noise.at(p * 2), (self.w, self.h))
        sway = np.sin(self.phase + 3 * angle + 0.45 * noise)
        dx = self.lift * self.amount * (0.93 * sway + 0.27 * noise)
        dy = self.lift * self.amount * (0.35 * np.sin(self.phase + angle * 5) + 0.11 * noise)
        fg = remap(self.rgba, self.x - dx, self.y - dy, clear=True)
        power = self.strength * self.heat * (0.32 + 0.36 * sway + 0.24 * noise)
        warm = self.plate + power[..., None] * np.array([42.0, 18.0, 3.0], np.float32)
        return warm * (1 - fg[:, :, 3:]) + fg[:, :, :3]
