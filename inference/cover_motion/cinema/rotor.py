"""Extract a rigid turning layer from a circular hub and a periodic outline."""

from math import cos, hypot, pi, sin, sqrt, tau

import cv2
import numpy as np

from ..planner import blur
from ..studio.core import Scene, kernel, remap, smooth
from .objects import over


def hub(rgb, guess):
    """Recover a circular pin inside a soft object proposal."""
    heat = cv2.resize(guess, rgb.shape[:2][::-1])
    count, _, stats, centers = cv2.connectedComponentsWithStats(np.uint8(heat > 0.20 * heat.max()))
    if count < 2:
        return None
    j = 1 + np.argmax(stats[1:, 4])
    x0, y0 = centers[j]
    radius = sqrt(stats[j, 4] / pi)
    if not 0.08 < radius / min(rgb.shape[:2]) < 0.43:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), max(0.6, radius * 0.01)), 43, 113)
    pins = []
    for path in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if len(path) < 32:
            continue
        (u, v), r = cv2.minEnclosingCircle(path)
        if hypot(u - x0, v - y0) > 0.32 * radius or not 0.075 * radius < r < 0.75 * radius:
            continue
        if cv2.contourArea(path) < 0.77 * pi * r**2:
            continue
        (x, y), (a, b), _ = cv2.fitEllipse(path)
        if a > 0.90 * b:
            pins.append(((a + b) / 4, x, y))
    return max(pins) if pins else None


def polar(image, cx, cy, start, end, samples):
    radius = np.arange(start, end, dtype=np.float32)[:, None]
    angle = np.arange(samples, dtype=np.float32) * np.float32(tau / samples)
    return remap(image, cx + radius * np.cos(angle), cy + radius * np.sin(angle)).astype(np.float32)


def periodic_outline(image, cx, cy, pin):
    """Locate a repeated radial profile and combine edge observations across all sectors."""
    h, w = image.shape[:2]
    limit = int(min(cx, cy, w - cx, h - cy) * 0.94)
    low = max(10, round(1.55 * pin))
    if low + 8 >= limit:
        return None
    sample = polar(image, cx, cy, low, limit, 512)
    signal = cv2.GaussianBlur(sample, (3, 3), 0.8)
    signal -= signal.mean(1, keepdims=True)
    contrast = np.sqrt((signal**2).mean((1, 2)))
    fourier = np.fft.rfft(signal, axis=1) / signal.shape[1]
    # Fraction of the RGB variation explained by a single real sinusoid.
    power = sqrt(2 / 3) * np.linalg.norm(fourier, axis=2)
    span = max(5, round(min(w, h) * 0.014) | 1)
    energy = cv2.blur(power / (contrast[:, None] + 4), (1, span))
    i, freq = np.unravel_index(energy[:, 7:37].argmax(), energy[:, 7:37].shape)
    repeats = int(freq) + 7
    radius = int(i) + low
    if energy[i, repeats] < 0.47 or power[i, repeats] < 12 or 1.22 * radius > limit:
        return None
    steps = 56
    first = round(0.79 * radius)
    strip = polar(image, cx, cy, first, round(1.29 * radius), repeats * steps)
    d = max(1, round(radius * 0.013))
    strip = cv2.GaussianBlur(strip, (3, 3), max(0.4, 0.4 * d))
    edges = np.sqrt(((strip[: -2 * d] - strip[2 * d :]) ** 2).mean(2))
    median = np.median(edges.reshape(len(edges), repeats, steps), axis=1)
    profile = first + d + median.argmax(0)
    if np.median(median.max(0)) < 20 or not 0.035 < profile.std() / radius < 0.11:
        return None
    # A flat printed dial and a spoked object need different treatment. The
    # outline of the latter has one clean rise and fall in each angular sector.
    if np.abs(profile - np.roll(profile, 1)).sum() > 3.6 * np.ptp(profile):
        return None
    unit = (np.roll(profile, 1) + 2 * profile + np.roll(profile, -1)) * 0.25
    y, x = np.indices((h, w), dtype=np.float32)
    phase = np.arctan2(y - cy, x - cx) * (repeats * steps / tau)
    rim = np.interp(phase, np.arange(steps), unit, period=steps)
    return (np.hypot(x - cx, y - cy) <= rim).astype(np.uint8), repeats


def refine_rim(image, rough, u):
    """Refit each outer edge while preserving the hub and the valleys between sectors."""
    padding = kernel(max(2, 5.7 * u))
    seed = cv2.erode(rough, padding)
    reach = cv2.dilate(rough, padding)
    label = rough + np.uint8(2)
    label[seed > 0] = cv2.GC_FGD
    label[reach == 0] = cv2.GC_BGD
    if not seed.any() or reach.all():
        return rough
    cv2.setRNGSeed(293)
    cv2.grabCut(image, label, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
    result = np.zeros_like(rough)
    parts = cv2.findContours(label % 2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not parts:
        return rough
    cv2.drawContours(result, [max(parts, key=cv2.contourArea)], -1, 1, -1)
    return result


class Turntable(Scene):
    """Turn a painted disk under stationary details. One pivot per separate mark."""

    def __init__(self, image, strength, power, fixed, reverse):
        super().__init__(image, strength, "local-spin", fixed)
        self.reverse = reverse
        self.dx = np.zeros_like(power)
        self.dy = np.zeros_like(power)
        inside = np.uint8(power)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(inside)
        depth = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        disks = []
        for j in range(1, n):
            x, y, w, h, _ = stats[j]
            roi = np.s_[y : y + h, x : x + w]
            _, r, _, (u, v) = cv2.minMaxLoc(depth[roi], mask=np.uint8(labels[roi] == j))
            cx, cy = int(x + u), int(y + v)
            # Re-measure with the true distance. A chamfer distance can
            # underestimate the radius of a large painted circle.
            dx, dy = self.x[roi] - cx, self.y[roi] - cy
            r = min(max(r, min(w, h) / 2 - 0.5), u, v, w - 1 - u, h - 1 - v)
            rim = smooth(r - np.hypot(dx, dy), 0, max(1.0, 2.5 * self.unit))
            rim *= labels[roi] == j
            self.dx[roi][rim > 0] = dx[rim > 0]
            self.dy[roi][rim > 0] = dy[rim > 0]
            self.control[roi] = np.maximum(self.control[roi], rim)
            disks.append([cx, cy, round(float(r), 2)])
        # Fill only covered foreground so the held ink cannot travel with
        # the source. Stationary pixels are composited back by Scene.frame.
        ink = np.uint8((fixed > 0) & (self.control > 0))
        self.source = image
        if ink.any() and not ink.all():
            self.source = cv2.inpaint(image, ink, max(2, 4 * self.unit), cv2.INPAINT_TELEA)
        self.control *= 1 - fixed
        self.guard = 1 - self.control
        self.info = {"disks": disks, "reverse": reverse}

    def draw(self, p, a):
        if self.strength < 0.75:
            angle = self.strength * (pi / 6) * sin(a)
        else:
            angle = (2 if self.strength >= 1.5 else 1) * a
        c, d = cos(angle) - 1, sin(-angle if self.reverse else angle)
        x = self.x + self.dx * c + self.dy * d
        y = self.y + self.dy * c - self.dx * d
        return remap(self.source, x, y).astype(np.float32)


class Rotor(Scene):
    """Rotate the layer, leaving its axis, backing and any explicitly held ink in place."""

    def __init__(self, s, strength, mask, pivot, repeats):
        super().__init__(s.image, strength, "rotor", s.guard)
        pin, self.cx, self.cy = pivot
        mask = refine_rim(s.image, mask, self.unit)
        self.cutout = self.matte = mask
        self.dx, self.dy = self.x - self.cx, self.y - self.cy
        dist = np.hypot(self.dx, self.dy)
        joint = 1 - smooth(dist, 1.08 * pin, 1.16 * pin + 1.5 * self.unit)
        self.guard = np.maximum(self.guard, joint)
        rgb = self.image.astype(np.float32)
        radius = np.max(dist[mask > 0])
        # The old shadow has the shape of the original rim. Reconstruct the
        # swept ring from material just outside it and cast a new shadow.
        pad = 0.095 * radius
        edge = radius + pad
        folded = 1 + np.maximum(0, edge - dist) * 1.56 / np.maximum(dist, 1)
        sx, sy = self.cx + self.dx * folded, self.cy + self.dy * folded
        # Reflected glints on a circuit or a window should not appear a
        # second time under the moving rim.
        low = cv2.medianBlur(self.image, max(3, round(radius * 0.14) | 1)).astype(np.float32)
        source = np.clip(rgb, low - 42, low + 42)
        patch = remap(source, sx, sy)
        blend = (1 - smooth(dist, radius, edge))[..., None]
        self.base = rgb + (blur(patch, max(0.6, 1.2 * self.unit)) - rgb) * blend
        self.blur = max(0.7, radius * 0.032)
        # Estimate the fixed light gradient across the moving material. The
        # direction stays in world space while the albedo rotates.
        annulus = (dist > pin * 1.28) & (dist < radius * 0.82) & (mask > 0)
        light = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        slope = np.zeros(2, np.float32)
        if annulus.sum() >= 16:
            p = np.column_stack((self.dx[annulus], self.dy[annulus])) / radius
            target = light[annulus]
            slope = np.linalg.lstsq(p, target - target.mean(), rcond=None)[0]
            slope /= max(float(target.mean()), float(np.linalg.norm(slope)) * 2.5, 1.0)
        self.shading = 1 + (slope[0] * self.dx + slope[1] * self.dy) / radius
        self.cast = np.rint(slope * radius * -0.25).astype(int)
        alpha = blur(mask.astype(np.float32), max(0.53, self.unit * 0.77))
        pigment = blur(rgb * mask[..., None], max(0.66, self.unit * 1.2))
        coverage = blur(mask.astype(np.float32), max(0.66, self.unit * 1.2))
        color = np.where(mask[..., None] > 0, rgb, pigment / np.maximum(coverage[..., None], 1e-4))
        self.layer = np.dstack((color * (alpha / np.maximum(self.shading, 0.45))[..., None], alpha))
        self.control = alpha * (1 - self.guard)
        self.info = {"axis": [round(self.cx, 2), round(self.cy, 2)], "sectors": repeats}
        self.extra["rotor"] = self.control

    def draw(self, p, a):
        # A small strength is an oscillation. Any continuous turn must finish
        # an integer revolution so the source texture meets itself at the seam.
        turn = a if self.strength >= 0.75 else 0.86 * self.strength * sin(a)
        c, d = cos(turn), sin(turn)
        x = self.cx + self.dx * c + self.dy * d
        y = self.cy + self.dy * c - self.dx * d
        layer = remap(self.layer, x, y, clear=True)
        shadow = blur(layer[..., 3], self.blur)
        shade = np.roll(shadow, tuple(self.cast[::-1]), axis=(0, 1))
        layer[..., :3] *= self.shading[..., None]
        return over(self.base * (1 - 0.64 * shade[..., None]), layer)


def turning_part(s, evidence, strength):
    pivot = hub(s.image, evidence.actors["circle"])
    if pivot is None:
        return None
    pin, cx, cy = pivot
    shape = periodic_outline(s.image, cx, cy, pin)
    if shape is None:
        return None
    mask, repeats = shape
    if (s.guard[mask > 0] > 0.4).mean() > 0.01:
        return None
    return Rotor(s, strength, mask, pivot, repeats)
