"""Falling streaks, individual impacts and drifting low fog on a printed seascape."""

from math import cos, pi, sin

import cv2
import numpy as np

from ..studio.ambient import print_strokes
from ..studio.core import Scene, kernel, patch, smooth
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
        self.range = (1 - smooth(self.y / self.h, 0.60, 1)) * (
            0.25 + 0.75 * smooth(self.y / self.h, 0, 0.23)
        )
        self.spray = []
        surface = self.water > 0.58
        ys, xs = np.nonzero(surface)
        if len(ys):
            for i in rng.choice(len(ys), min(len(ys), 62), replace=False):
                self.spray.append(
                    (int(xs[i]), int(ys[i]), rng.uniform(), rng.uniform(0.7, 1.38) * u)
                )
        self.back_tint = np.percentile(s.image.reshape(-1, 3), 91, axis=0).astype(
            np.float32
        )
        self.control = np.maximum(self.control, self.range * 0.6) * (1 - self.guard)
        self.extra["rain"] = self.range
        self.info["impact_count"] = len(self.spray)

    def draw(self, p, angle):
        rgb = super().draw(p, angle)
        fog = translate(self.fog, p)
        veil = (
            patch((self.w, self.h), smooth(fog + 0.38 * self.gust * cos(angle), -1, 2))
            * self.range
        )
        rgb += (self.back_tint - rgb) * ((veil - 0.12) * 0.32 * self.strength)[
            ..., None
        ]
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
            rgb[r] += (
                self.strength
                * flash[..., None]
                * sin(pi * life)
                * 34
                * self.water[r][..., None]
            )
        return rgb


def hanging_drops(s):
    """Locate discrete beads against a window, skipping long strokes and the lettering."""
    rgb = s.image
    h, w = rgb.shape[:2]
    u = s.unit
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel(max(3, 16 * u)))
    specks = cv2.morphologyEx(np.uint8(dark > 33), cv2.MORPH_CLOSE, kernel(max(1, u)))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(specks)
    stop = (s.guard > 0.08) | ((rgb.max(2) - rgb.min(2)) > 74)
    candidates = []
    for j, (x, y, a, b, area) in enumerate(stats[1:], 1):
        if not (6 * u < a < 41 * u and 7 * u < b < 38 * u and 0.45 < b / a < 1.9):
            continue
        if not (0.14 * a * b < area < 0.91 * a * b and 0.09 * h < y < 0.84 * h):
            continue
        margin = max(5, round(8 * u))
        if min(x, w - x - a, y, h - y - b) < 2 * margin:
            continue
        r = np.s_[y - margin : y + b + margin, x - margin : x + a + margin]
        if stop[r].any():
            continue
        mask = np.uint8(ids[r] == j)
        cv2.fillConvexPoly(mask, cv2.convexHull(cv2.findNonZero(mask)), 1)
        ring = cv2.dilate(mask, kernel(margin)) - cv2.dilate(mask, kernel(margin - 2))
        rim = gray[r][ring > 0]
        if rim.size < 6 or rim.std() > 25 or np.percentile(dark[r], 98) < 48:
            continue
        clear = np.flatnonzero(
            stop[y : min(h, y + round(0.3 * h)), x - margin : x + a + margin].any(1)
        )
        travel = (clear[0] if clear.size else min(0.30 * h, h - y)) - b - margin * 2
        if travel > 0.062 * h:
            candidates.append((j, r, mask, float(travel)))
    if not 10 <= len(candidates) <= 210:
        return []
    # Limit moving beads and keep neighboring tracks from moving as one band.
    taken = np.zeros(w, np.uint8)
    result = []
    for _, r, mask, travel in sorted(
        candidates, key=lambda t: t[2].sum(), reverse=True
    ):
        if taken[r[1]].any():
            continue
        taken[r[1]] = 1
        result.append((r, mask, travel))
        if len(result) >= 17:
            break
    return result if len(result) >= 6 else []


class Beads(Scene):
    """Release drops in staggered cycles, carrying their own dark rims and refracted highlights."""

    def __init__(self, s, strength, tracks):
        super().__init__(s.image, strength, "window-drops", s.guard)
        rng = np.random.default_rng(943)
        hole = np.zeros_like(s.guard, np.uint8)
        self.beads = []
        for r, mask, limit in tracks:
            ys, xs = r
            shape = cv2.dilate(mask, kernel(max(2, 5.1 * self.unit)))
            hole[r] = shape
            length = limit * rng.uniform(0.67, 0.96)
            self.control[ys.start : ys.stop + int(length), xs] = 1
            self.beads.append(
                (r, float(rng.uniform()), length, float(rng.uniform(-1.9, 1.9)))
            )
        # Estimate the glass on both sides of a drop. The bright refracted
        # patch below a crescent is part of the same object as its dark rim.
        clean = cv2.inpaint(s.image, hole, max(2, 4.2 * self.unit), cv2.INPAINT_NS)
        self.back = clean.astype(np.float32)
        self.detail = s.image - self.back
        self.alpha = cv2.GaussianBlur(
            hole.astype(np.float32), (0, 0), max(0.6, self.unit)
        )
        self.info["droplets"] = len(tracks)
        self.extra["beads"] = hole

    def draw(self, p, angle):
        canvas = self.back.copy()
        u = self.unit
        gain = min(1, self.strength)
        for r, phase, length, slide in self.beads:
            age = (p + phase) % 1
            # Condensation, delayed breakaway, acceleration, then absorption.
            growth = smooth(age, 0.0, 0.28)
            fall = max(0.0, (age - 0.39) / 0.61)
            speed = fall * (1 - smooth(age, 0.84, 1))
            advance = fall**1.64
            fade = 1 - smooth(age, 0.79, 1)
            dx = slide * u * advance
            dy = length * min(1, self.strength) * advance
            sx = (0.63 + 0.37 * growth) * (1 - 0.22 * speed)
            sy = (0.57 + 0.43 * growth) * (1 + 0.31 * speed)
            src = self.detail[r]
            h, w = src.shape[:2]
            top, x = r[0].start, r[1].start
            y = min(self.h - h, top + round(dy))
            matrix = np.float32(
                [
                    [sx, 0, (1 - sx) * w / 2 + dx],
                    [0, sy, (1 - sy) * h / 2 + top + dy - y],
                ]
            )
            # Warp differences from the clean plate; the new patch inherits
            # its background color even when the surface has a gradient.
            drop = cv2.warpAffine(src, matrix, (w, h))
            target = np.s_[y : y + h, x : x + w]
            # A bead obscures the smaller beads it crosses. Never add their
            # dark rims twice. Tint the moving layer with the local glass.
            alpha = cv2.warpAffine(self.alpha[r], matrix, (w, h))
            halo = self.back[top : top + h, x : x + w]
            clean = np.mean(halo[:3], axis=(0, 1))
            composite = drop + (clean - canvas[target]) * alpha[..., None]
            canvas[target] += composite * (growth * fade)
        if gain != 1:
            canvas = cv2.addWeighted(
                canvas, gain, self.image, 1 - gain, 0, dtype=cv2.CV_32F
            )
        return canvas
