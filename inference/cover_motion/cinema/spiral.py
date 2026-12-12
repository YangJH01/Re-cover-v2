"""Fit curved flow to a drawn spiral, including arcs that leave the crop."""

from math import cos, hypot, sin, tan, tau

import cv2
import numpy as np

from ..studio.core import Scene, blur, kernel, remap, smooth


def spiral_center(image, guard):
    scale = 192 / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    gray = blur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32), 0.92)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    valid = (mag > max(9, np.percentile(mag, 69))) & (cv2.resize(guard, (w, h)) < 0.10)
    if valid.mean() < 0.015:
        return None
    y, x = np.nonzero(valid)
    x, y = x.astype(np.float32), y.astype(np.float32)
    dx, dy = gx[valid] / mag[valid], gy[valid] / mag[valid]

    def fit(u, v):
        a = np.column_stack((u, v))
        rhs = u * x + v * y
        return np.linalg.solve(a.T @ a + 1e-5 * np.eye(2), a.T @ rhs)

    # Gradients of a logarithmic spiral make the same angle with the
    # radius at every scale. Doubling angles makes opposite signs agree.
    cx, cy = fit(-dy, dx)
    for _ in range(5):
        vx, vy = x - cx, y - cy
        r = np.maximum(np.hypot(vx, vy), 2)
        dot = (dx * vx + dy * vy) / r
        cross = (dx * vy - dy * vx) / r
        angle = 0.5 * np.arctan2(
            (2 * dot * cross).mean(), (dot * dot - cross * cross).mean()
        )
        u, v = dx * cos(angle) - dy * sin(angle), dy * cos(angle) + dx * sin(angle)
        error = (-v * vx + u * vy) / r
        weight = 1 / np.sqrt((1 + (error / 0.17) ** 2) * (r + 6))
        cx, cy = fit(-v * weight, u * weight)
    if np.mean(abs(error) < 0.2) < 0.65 or not 0.03 < abs(angle) < 0.23:
        return None
    if not 0 <= cx < w or not 0 <= cy < h:
        return None
    return round((cx + 0.5) / scale - 0.5), round((cy + 0.5) / scale - 0.5), tan(angle)


def ink_mask(image, words, u):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    tip = kernel(max(2, 6.4 * u))
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tip).astype(np.float32)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, tip).astype(np.float32)
    here = words > 0.16
    if (bright[here] > 45).sum() >= (dark[here] > 45).sum():
        ink = np.maximum(
            smooth(image.min(2).astype(np.float32), 84, 170), smooth(bright, 48, 140)
        )
    else:
        ink = smooth(dark, 30, 120)
    return ink * here


def spiral_plate(image, ink, cx, cy, pitch):
    """Propagate color along the same winding curve through type and out of frame."""
    h, w = image.shape[:2]
    u = min(h, w) / 640
    radius = int(hypot(max(cx, w - cx), max(cy, h - cy))) + 5
    samples = max(64, round(2048 * u))
    mask = 1 - cv2.dilate(np.uint8(ink > 0.10), kernel(max(1, 2 * u)))
    r = np.arange(radius + 1, dtype=np.float32)[:, None]
    theta = (
        np.arange(samples, dtype=np.float32)[None, :] * tau / samples
        + np.log(np.maximum(2, r)) / pitch
    )
    sx, sy = cx + r * np.cos(theta), cy + r * np.sin(theta)
    valid = remap(mask * 255, sx, sy, clear=True) > 247
    rgba = np.empty((*valid.shape, 4), np.float32)
    rgba[..., :3] = remap(image, sx, sy, clear=True)
    rgba[..., 3] = 1
    rgba *= valid[..., None]
    # Normalized exponential interpolation in both directions. A hard
    # nearest sample would leave seams where the nearest turn changes.
    filtered = rgba.copy()
    decay = float(np.exp(-0.075 / max(0.25, u)))
    for i in range(1, radius + 1):
        filtered[i] += decay * filtered[i - 1]
    state = rgba[-1].copy()
    for i in range(radius - 1, -1, -1):
        filtered[i] += decay * state
        state = rgba[i] + decay * state
    filtered = cv2.GaussianBlur(filtered, (25, 5), 5.4, sigmaY=1)
    filled = filtered[..., :3] / np.maximum(1e-32, filtered[..., 3:])
    y, x = np.indices((2 * radius + 1, 2 * radius + 1), np.float32) - radius
    distance = np.hypot(x, y)
    phase = np.arctan2(y, x) - np.log(np.maximum(2, distance)) / pitch
    plate = cv2.remap(
        filled,
        phase * (samples / tau),
        distance,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    # Restore original detail inside the crop. Match the high-frequency
    # variation outside it, using one fixed realization for the entire clip.
    picture = image.astype(np.float32)
    residual = picture - blur(picture, 1)
    grain = np.median(np.abs(residual[mask > 0]), axis=0) / 0.675
    rng = np.random.default_rng(82)
    plate += rng.standard_normal((*distance.shape, 1), dtype=np.float32) * grain * 1.35
    inside = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    fade = smooth(inside, 0, 43 * u)[..., None]
    crop = plate[radius - cy : radius - cy + h, radius - cx : radius - cx + w]
    crop += (picture - crop) * fade
    rgb = np.uint8(plate.clip(0, 255))
    # Angular anti-aliasing. Filter the moving layer once, leaving printed
    # letters sharp. Farther parts of a turning image move more per frame.
    integrated = rgb.astype(np.float32) * 0.25
    for degrees, weight in ((0.15, 0.25), (0.3, 0.125)):
        for sign in (-1, 1):
            transform = cv2.getRotationMatrix2D((radius, radius), sign * degrees, 1)
            sample = cv2.warpAffine(rgb, transform, rgb.shape[1::-1])
            integrated += weight * sample
    return np.uint8(np.rint(integrated)), radius


class Spiral(Scene):
    def __init__(self, s, strength, pivot):
        cx, cy, pitch = pivot
        h, w = s.image.shape[:2]
        clearance = min(cx, cy, w - cx, h - cy)
        self.full = (
            clearance > 0.18 * min(w, h)
            and abs(pitch) > 0.05
            and strength >= 0.75
            and max(w, h) <= 1024
        )
        guard = ink_mask(s.image, s.guard, s.unit) if self.full else s.guard
        super().__init__(s.image, strength, "spiral", guard)
        self.cx, self.cy = cx, cy
        self.sign = 1 if pitch > 0 else -1
        self.info = {"axis": [cx, cy], "pitch": round(pitch, 4), "turn": self.full}
        if self.full:
            self.plate, self.radius = spiral_plate(s.image, guard, cx, cy, pitch)
            self.control = 1 - guard
        else:
            self.dx, self.dy = self.x - cx, self.y - cy
            r = np.hypot(self.dx, self.dy) / self.unit
            free = cv2.distanceTransform(
                np.pad(np.uint8(guard < 0.21), 1), cv2.DIST_L2, 5
            )[1:-1, 1:-1]
            self.control = smooth(free / self.unit / (24 + r * 0.11)) * (
                1 - smooth(r, 345, 576)
            )
            self.phase = r * 0.0026

    def draw(self, p, a):
        if self.full:
            # Only complete turns can use a constant angular speed.
            # Avoid an unusually sharp axis-aligned sample at the loop boundary.
            angle = a + 0.013
            c, d = cos(angle), self.sign * sin(angle)
            sx = self.radius - self.cx * c - self.cy * d
            sy = self.radius + self.cx * d - self.cy * c
            matrix = np.float32([[c, d, sx], [-d, c, sy]])
            return cv2.warpAffine(
                self.plate,
                matrix,
                (self.w, self.h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            ).astype(np.float32)
        turn = (
            self.strength
            * self.control
            * (
                0.088 * np.sin(a - self.phase)
                + 0.027 * np.cos(2 * a - 1.16 * self.phase)
            )
        )
        c, d = np.cos(turn), np.sin(turn)
        return remap(
            self.image,
            self.cx + c * self.dx + d * self.dy,
            self.cy + c * self.dy - d * self.dx,
        ).astype(np.float32)
