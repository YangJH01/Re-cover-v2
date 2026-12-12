"""Separate printed wheels when several partially hide one another."""

from math import cos, hypot, pi, sin, tau

import cv2
import numpy as np

from ..studio.core import Scene, blur, kernel, remap, smooth
from .graphics import circle_evidence
from .objects import over


def tooth_frequency(gray, x, y, pin):
    # A small center error destroys a high-frequency peak. Refine on a
    # short radial strip instead of requiring the whole circle to be seen.
    a = np.arange(768, dtype=np.float32)[None, :] * (tau / 768)
    ca, sa = np.cos(a), np.sin(a)
    h, w = gray.shape

    def search(cx, cy, first, last, step):
        r = np.arange(first, last, step, dtype=np.float32)[:, None]
        u, v = cx + r * ca, cy + r * sa
        seen = np.uint8((u > 1) & (v > 1) & (u < w - 2) & (v < h - 2))
        strip = remap(gray, u, v)
        high = strip - cv2.blur(strip, (15, 1))
        high *= cv2.erode(seen, np.ones((1, 15), np.uint8))
        high = cv2.blur(high, (1, max(1, round(pin * 0.096 / step))))
        freq = abs(np.fft.rfft(high, axis=1)[:, 36:117]) / np.maximum(
            307, seen.sum(1)[:, None]
        )
        i, j = np.unravel_index(freq.argmax(), freq.shape)
        return float(freq[i, j]), int(j + 36), int(first + i * step), cx, cy

    best = search(x, y, round(1.75 * pin), round(3.8 * pin), 2)
    for d, span in [(3, 3), (1, 2), (0.5, 1)]:
        _, _, r, cx, cy = best
        steps = range(-span, span + 1)
        best = max(
            best,
            *(
                search(cx + i * d, cy + j * d, r - 14, r + 15, 1)
                for i in steps
                for j in steps
            ),
        )
    return best


def strip(image, cx, cy, radii, count):
    h, w = image.shape[:2]
    angle = np.arange(count, dtype=np.float32)[None, :] * (tau / count)
    x = cx + radii[:, None] * np.cos(angle)
    y = cy + radii[:, None] * np.sin(angle)
    ok = (x >= 1) & (y >= 1) & (x <= w - 2) & (y <= h - 2)
    return remap(image, x, y, clear=True), ok


def layout(image, cx, cy, r, teeth):
    """Fold sectors to locate the repeating spokes, hub, inner rim and teeth."""
    sample, visible = strip(
        image,
        cx,
        cy,
        np.arange(round(0.43 * r), round(0.825 * r), dtype=np.float32),
        768,
    )
    ink = (
        255.0 - sample.min(2).astype(np.float32) + 0.7 * np.ptp(sample, axis=2)
    ) / 255
    counts = np.maximum(1, visible.sum(1, keepdims=True))
    delta = ink - (ink * visible).sum(1, keepdims=True) / counts
    spectrum = np.fft.rfft(delta * visible, axis=1) / counts
    energy = abs(spectrum.mean(0))[3:13] * np.linspace(1, 0.83, 10)
    if energy.max() < 0.054:
        return None
    n = 3 + int(energy.argmax())
    width = round(tau * r / n)
    count = width * n
    sample, ok = strip(
        image, cx, cy, np.arange(round(1.11 * r), dtype=np.float32), count
    )
    tone = 1 - sample.min(2).astype(np.float32) / 255
    ink = smooth(tone, 0.18, 0.48)
    folded = (ink * ok).reshape(len(ok), n, width).sum(1) / np.maximum(
        1, ok.reshape(len(ok), n, width).sum(1)
    )
    spoke = folded[round(0.44 * r) : round(0.8 * r)].mean(0).astype(np.float32)
    spoke = cv2.blur(spoke[None, :], (9, 1))[0]
    duty = np.mean(spoke > 0.67)
    if spoke.max() < 0.8 or not 0.035 < duty < 0.32:
        return None
    peak = spoke.argmax()
    offsets = (
        np.flatnonzero(spoke >= 0.83 * spoke.max()) - peak + 0.5 * width
    ) % width - 0.5 * width
    axis = (peak + offsets[abs(offsets) < 0.13 * width].mean()) * tau / count
    edge = np.abs(cv2.Sobel(folded.mean(1)[:, None], cv2.CV_64F, 0, 1)).ravel()

    def transition(lo, hi):
        start = round(lo * r)
        return start + edge[start : round(hi * r)].argmax()

    hub, rim = transition(0.25, 0.44), transition(0.795, 0.938)
    a = round(0.925 * r)
    surface, seen = strip(
        image, cx, cy, np.arange(a, round(1.09 * r), dtype=np.float32), teeth * 24
    )
    pixels = smooth(255.0 - surface.min(2).astype(np.float32), 24, 95)
    shape = seen.reshape(len(seen), teeth, 24)
    coverage = (pixels.reshape(shape.shape) * shape).sum(1) / np.maximum(
        shape.sum(1), 1
    )
    profile = (coverage > 0.63).sum(0) + a
    phase = np.angle(np.fft.rfft(profile)[1])
    return n, axis, hub, rim, duty * 0.315 * tau * r / n, phase


def extract(image, front, cx, cy, r, teeth, geometry, u):
    """Keep observed pigment. Reconstruct occluded details from adjacent sectors."""
    n, axis, hub, rim, width, phase = geometry
    h, w = image.shape[:2]
    pad = round(1.1 * r) + 2
    y, x = np.indices((2 * pad + 1, 2 * pad + 1), dtype=np.float32) - pad
    distance = np.hypot(x, y)
    angle = np.arctan2(y, x)
    surface = r * (1 + 0.033 * np.tanh(2.45 * np.cos(angle * teeth + phase)))
    arm = distance * abs(np.sin((angle - axis + pi / n) % (tau / n) - pi / n))
    shape = np.minimum(
        np.maximum.reduce([hub - distance, width - arm, distance - rim]),
        surface - distance,
    )
    a, b = x + cx, y + cy
    source = remap(image, a, b)
    visible = (
        (a >= 1) & (b >= 1) & (a < w - 2) & (b < h - 2) & (remap(front, a, b) < 0.3)
    )
    alpha = smooth(255.0 - source.min(2), 40, 93)
    pure = visible & (alpha > 0.95)
    known = pure & (shape > 1)
    if not np.any(known & (distance > hub)):
        return None
    pigment = source.copy()
    found = known.copy()
    for j in sorted(range(1, n), key=lambda i: min(i, n - i)):
        phi = tau * j / n
        sx = pad + x * cos(phi) - y * sin(phi)
        sy = pad + y * cos(phi) + x * sin(phi)
        take = (~found) & (shape > 0) & (remap(np.uint8(known) * 255, sx, sy) > 210)
        pigment[take] = remap(source, sx, sy)[take]
        found |= take
    pigment[~found] = np.median(source[known & (distance > hub)][::3], axis=0)
    dark = np.percentile(source[pure][::3], 10, axis=0).astype(np.float32)
    pigment = dark + (pigment - dark) * smooth(shape, 1.45 * u, 3.65 * u)[..., None]
    paint = (shape >= -3 * u) & visible & (alpha > 0.4)
    pigment[paint] = source[paint]
    opacity = np.where(
        visible, alpha * smooth(shape, -4 * u, -0.8 * u), smooth(shape, -0.5, 1)
    )
    opacity = np.maximum(opacity, smooth(shape, 2.1 * u, 5 * u))
    layer = blur(
        np.dstack((pigment * opacity[..., None], opacity)).astype(np.float32),
        max(0.55, 0.67 * u),
    )
    return layer, pad, np.float32(shape > -8 * u)


def clockwork(s, strength):
    if (
        s.guard.mean() > 0.06
        or min(s.grid) < 256
        or max(s.grid) > 1024
        or np.mean(s.image[::3, ::3].min(2) > 238) < 0.18
    ):
        return None
    centers = []
    for _, x, y, pin, rings in circle_evidence(s.image):
        if pin >= 0.22 * min(s.grid) and rings >= 2:
            pin = round(pin / 3)
        if not 0.055 * min(s.grid) < pin < 0.22 * min(s.grid):
            continue
        if all(hypot(a - x, b - y) > max(pin, r) for a, b, r in centers):
            centers.append((x, y, pin))
    if len(centers) < 2:
        return None
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    wheels = []
    for x, y, pin in centers[:5]:
        score, n, r, cx, cy = tooth_frequency(gray, x, y, pin)
        if score < 16 and pin >= 0.14 * min(s.grid):
            score, n, r, cx, cy = tooth_frequency(gray, x, y, round(pin / 3))
        if score < 16 or r < 24 or r > 0.68 * min(s.grid):
            continue
        geometry = layout(s.image, cx, cy, r, n)
        if geometry is not None:
            wheels.append((r, cx, cy, n, geometry))
    if len(wheels) < 2:
        return None
    wheels.sort(reverse=True)
    raw = s.image.astype(np.float32)
    front = np.zeros(gray.shape, np.float32)
    layers = []
    y, x = np.indices(gray.shape, dtype=np.float32)
    for r, cx, cy, n, geometry in wheels:
        result = extract(raw, front, cx, cy, r, n, geometry, s.unit)
        if result is None:
            continue
        layer, pad, coverage = result
        layers.append((layer, pad, cx, cy, n))
        front = np.maximum(
            front, remap(coverage, x - cx + pad, y - cy + pad, clear=True)
        )
    if len(layers) < 2 or front.mean() > 0.83:
        return None
    return Clockwork(s, strength, layers, front)


class Clockwork(Scene):
    def __init__(self, s, strength, layers, front):
        super().__init__(s.image, strength, "clockwork", s.guard * (1 - front))
        self.layers = layers
        self.control = front
        self.info = {"axes": [[x, y, n] for _, _, x, y, n in layers]}
        # Only flat, light grounds reach this stage. Remove old radial traces
        # and interpolate the far plane behind the restored detail.
        u = self.unit
        bg = self.image.astype(np.float32)
        paper = bg[(front == 0) & (bg.min(2) > 239)]
        fill = np.median(paper, axis=0) if len(paper) else 255.0
        bg[front > 0] = fill
        ink = np.uint8(bg.min(2) < 175)
        count, ids = cv2.connectedComponents(ink)
        core = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel(max(1, 1.5 * u)))
        keep = (
            np.bincount(ids.ravel(), weights=core.ravel(), minlength=count) > 55 * u * u
        )
        seen = cv2.dilate(np.uint8(keep[ids]), kernel(max(1, 2.45 * u)))
        bg[seen == 0] = fill
        area = 1 - front
        support = blur(area, max(1, 14 * u))
        plate = blur(bg * area[..., None], max(1, 14 * u)) / np.maximum(
            support[..., None], 0.01
        )
        back = fill + (plate - fill) * smooth(support, 0.06, 0.25)[..., None]
        self.base = blur(
            bg * area[..., None] + back * front[..., None], max(1, 2.1 * u)
        )

    def draw(self, p, a):
        rgb = self.base
        # Oscillation returns each texture to its own starting angle, even
        # for different tooth counts. Alternate the visible directions.
        turn = self.strength * (0.46 * sin(a) + 0.018 * sin(3 * a)) * self.layers[0][-1]
        for i in reversed(range(len(self.layers))):
            layer, pad, cx, cy, n = self.layers[i]
            angle = (-1) ** i * turn / n
            c, d = cos(angle), sin(angle)
            matrix = np.float32(
                [[c, d, pad - cx * c - cy * d], [-d, c, pad + cx * d - cy * c]]
            )
            moved = cv2.warpAffine(
                layer,
                matrix,
                (self.w, self.h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            rgb = over(rgb, moved)
        return rgb
