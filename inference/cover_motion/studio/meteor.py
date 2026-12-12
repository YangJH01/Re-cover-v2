"""Find a luminous streak, separate the glow and let the moving head pass behind clouds."""

import math
from math import cos, sin

import cv2
import numpy as np

from ..planner import blur
from .core import Scene, kernel, remap, smooth


def _trace(image):
    h, w = image.shape[:2]
    f = image.astype(np.float32)
    r, g, b = f.transpose(2, 0, 1)
    sig = (0.64 * g + 0.36 * b) * smooth(b - r, 36, 68) * smooth(g - r, 12, 40)
    sig = blur(sig, max(0.75, min(w, h) / 615))
    ix = np.argmax(sig, axis=1)
    val = np.max(sig, 1)
    y = np.arange(h) / h
    visible = val > 155
    if visible.sum() < 0.18 * h:
        return
    for _ in range(5):
        coeff = np.polyfit(y[visible], ix[visible] / w, 2, w=(val[visible] - 136) ** 0.58)
        reference = np.polyval(coeff, y) * w
        visible = (val > 145) & (abs(ix - reference) < 0.056 * w)
        if visible.sum() < 0.22 * h:
            return
    dy = np.polyval(np.polyder(coeff), y)
    extent = np.percentile(y[visible], [1, 99])
    if extent[1] - extent[0] < 0.46 or not 0.105 < abs(dy.mean()) < 1.65 or np.ptp(dy) > 0.8:
        return
    return reference


def _ridge(image, path):
    h, w = image.shape[:2]
    u = min(h, w) / 640
    r, g, b = image.astype("float32").transpose(2, 0, 1)
    light = 0.65 * g + 0.35 * r
    sharp = light - blur(light, max(1, u * 4))
    potential = 0.25 * g + 0.22 * r + 0.12 * b + sharp * 0.9
    x = np.arange(w, dtype=np.float32)
    potential -= np.abs(x[None, :] - path[:, None]) * 0.75 / u
    stride = max(1, round(3 * u))
    # Track a chromatic ridge. Traverse gaps with the estimated slope.
    ref = np.asarray(path)
    err = np.arange(-round(0.052 * w), round(0.052 * w) + 1)
    xx = np.clip((ref[:, None] + err[None, :]).round().astype(int), 0, w - 1)
    yy = np.arange(h)[:, None]
    score = potential[yy, xx]
    grid = np.arange(len(err))
    fare = (grid[:, None] - grid[None, :]) ** 2 * (10.0 / u)
    fare[abs(grid[:, None] - grid[None, :]) > stride] = 1e6
    acc = score[0]
    parents = []
    for sf in score[1:]:
        cost = acc[None, :] - fare
        prev = cost.argmax(1)
        parents.append(prev)
        acc = sf + cost[grid, prev]
    track = np.empty(h, int)
    track[-1] = acc.argmax()
    for i in range(h - 2, -1, -1):
        track[i] = parents[i][track[i + 1]]
    best = ref + err[track]
    # Smooth measurement noise without straightening the bottom of the arc.
    residual = (best - path).astype(np.float32)[:, None]
    return path + cv2.GaussianBlur(residual, (1, 0), 10 * u)[:, 0]


def _branch(image, path):
    h, w = image.shape[:2]
    _, g, b = image.astype(np.float32).transpose(2, 0, 1)
    sign = np.sign(path[0] - path[-1])
    y = np.arange(h) / h
    dx = (np.arange(w, dtype=np.float32)[None, :] - path[:, None]) * sign / w
    chroma = b - 0.46 * g
    hp = chroma - blur(chroma, 4)
    high = hp * ((b > 99) & (b - g > 29) & (dx > 0.043) & (dx < 0.20))
    x = high.argmax(1)
    val = high.max(1)
    good = (val > 14) & (y > 0.62)
    for _ in range(4):
        if good.sum() < 0.067 * h or np.ptp(y[good]) < 0.115:
            return
        fit = np.polyfit(y[good], x[good] / w, 2, w=np.sqrt(val[good]))
        curve = np.polyval(fit, y) * w
        good = (val > 12) & (y > 0.59) & (np.abs(x - curve) < 0.014 * w)
    if not good.any() or not 0.045 < np.abs(curve[good] - path[good]).mean() / w < 0.17:
        return
    return curve / w, float(y[good].min()), float(y[good].max())


def find_meteor(image):
    small = cv2.resize(image, (640, 640), interpolation=cv2.INTER_LINEAR)
    p = _trace(small)
    if p is None:
        return
    path = _ridge(small, p)
    branch = _branch(small, path)
    h, w = image.shape[:2]

    def scale(series):
        return (np.interp((np.arange(h) + 0.5) * 640 / h - 0.5, np.arange(640), series) * w).astype(
            np.float32
        )

    if branch is not None:
        branch = (scale(branch[0]), branch[1], branch[2])
    return scale(path / 640), branch


def _flare(frame, cx, cy, angle, unit, amount, tint, occlusion):
    h, w = frame.shape[:2]
    radius = max(3, round(49 * unit))
    x0, x1 = max(0, int(cx) - radius), min(w, int(cx) + radius + 1)
    y0, y1 = max(0, int(cy) - radius), min(h, int(cy) + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return
    y, x = np.indices((y1 - y0, x1 - x0), dtype=np.float32)
    x = (x + x0 - cx) / unit
    y = (y + y0 - cy) / unit
    u = x * cos(angle) + y * sin(angle)
    v = x * -sin(angle) + y * cos(angle)
    d = u * u + v * v
    halo = np.exp(-d / 510) + 1.31 * np.exp(-d / 89)
    shine = 1.50 * np.exp(-u * u / 11 - v * v / 21) + 0.35 * np.exp(-u * u / 2.2 - v * v / 192)
    cross = np.exp(-np.abs(u * 1.05 - 0.55 * v) / 0.65 - np.abs(v) / 9) + np.exp(
        -np.abs(v + 0.6 * u) / 0.56 - np.abs(u) / 16
    )
    light = halo[..., None] * tint + (shine + 0.32 * cross)[..., None] * 233
    frame[y0:y1, x0:x1] += light * amount * occlusion[y0:y1, x0:x1, None]


class MeteorScene(Scene):
    def __init__(self, image, strength, guard, trail):
        super().__init__(image, strength, "meteor", guard)
        h, w = self.h, self.w
        self.path, self.branch = trail
        self.fragments = ()
        u = self.unit
        f = image.astype(np.float32)
        r, g, b = f.transpose(2, 0, 1)
        nx = (self.x - self.path[:, None]) / w
        ny = self.y / h
        right = np.sign(self.path[0] - self.path[-1]) * nx
        width = 0.020 + 0.130 * (1 - ny) ** 1.75
        band = 1 - smooth(np.abs(right - 0.23 * width) / width, 0.49, 1.20)
        # Estimate occlusion before removing emission. Clouds cover the dim parts of the trail.
        light = np.maximum(smooth(b, 147, 193), smooth(b - np.minimum(r, g), 70, 110))
        self.occlusion = blur(light, max(0.5, u * 1.2))
        erase = band * light
        # The lower streak is narrower and less saturated, especially its two
        # terminal pixels. Remove those before drawing a new moving tip.
        lower = smooth(ny, 0.54, 0.68) * (1 - smooth(ny, 0.925, 0.956))
        fine = (1 - smooth(np.abs(nx), 0.014, 0.044)) * lower
        erase = np.maximum(erase, fine * np.maximum(smooth(b - g, 30, 48), smooth(b - r, 66, 112)))
        erase = np.maximum(erase, (1 - smooth(np.abs(nx), 0.009, 0.016)) * lower)
        if self.branch is not None:
            branch, start, end = self.branch
            second_x = (self.x - branch[:, None]) / w
            self.secondary = np.exp(-((second_x / 0.003) ** 2)) * smooth(ny, start - 0.035, start)
            self.branch_zone = (1 - smooth(np.abs(second_x), 0.008, 0.019)) * smooth(
                ny, start - 0.025, start + 0.028
            )
            self.branch_zone *= 1 - smooth(ny, end, end + 0.025)
            erase = np.maximum(erase, self.branch_zone)
        # Screen blend the original painting back into the moving wake.
        selected = cv2.dilate((erase > 0.28).astype(np.uint8), kernel(max(1, u * 2)))
        small = (max(16, w // 3), max(16, h // 3))
        fill = cv2.inpaint(
            cv2.resize(image, small, interpolation=cv2.INTER_AREA),
            cv2.resize(selected, small, interpolation=cv2.INTER_AREA),
            4,
            cv2.INPAINT_NS,
        )
        plate = cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        core = np.exp(-((nx / 0.005) ** 2))
        erase = blur(np.maximum(erase, core * light), max(0.45, u * 1.18))
        erase = np.maximum(erase, smooth(erase, 0.44, 0.87))
        self.glow = (f - plate).clip(0, 255) * erase[..., None]
        self.track = (core * 0.64 + np.exp(-((nx / 0.024) ** 2)) * 0.31) * self.occlusion
        self.aura = np.exp(-((nx / 0.068) ** 2))
        # Do not push the tail sideways with the lower clouds.
        # Move cloud texture smoothly through the visibility transition. A sharp
        # guard on the velocity would fold the sky back over the printed title.
        margin = cv2.distanceTransform((self.guard < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        self.drift = 1 - 0.87 * blur(self.aura * self.occlusion, max(1.0, u * (5 + 5 * strength)))
        self.drift *= smooth(margin, 0, u * (10 + 17 * strength))
        self.drift *= 0.55 + 0.65 * smooth(ny, 0.24, 0.82)
        self.control = np.maximum(self.aura, 0.28 * self.drift)
        self.extra = {"occlusion": self.occlusion, "trail": self.track}
        self.info = {
            "split": self.branch is not None,
            "direction": "down-left" if self.path[0] > self.path[-1] else "down-right",
        }
        self.ice = np.array([58, 127, 189], np.float32)
        self.pink = np.array([196, 82, 109], np.float32)

    def _spark(self, frame, path, t, level, scale, tint, occlusion):
        y = t * self.h
        if not -0.10 < t < 1.10:
            return
        x = np.interp(y, np.arange(self.h), path)
        i = int(np.clip(y, 1, self.h - 2))
        angle = math.atan2(float(path[i - 1] - path[i + 1]), 2.0)
        _flare(frame, x, y, angle, self.unit * scale, level, tint, occlusion)

    def draw(self, p, angle):
        s = self.strength
        u = self.unit
        front = -0.11 + 1.05 * p + 0.68 * p * p
        dist = front - self.y / self.h
        wake = smooth(dist, -0.025, 0.02) * (1 - smooth(dist, 0.14, 0.58))
        if self.branch is not None:
            lag = dist - 0.14 * (front - self.branch[1])
            secondary = smooth(lag, -0.025, 0.02) * (1 - smooth(lag, 0.095, 0.35))
            wake += (secondary - wake) * self.branch_zone
        fading = smooth(front, -0.08, 0.01) * (1 - smooth(front, 1.04, 1.41))
        pulse = 0.51 + 0.26 * sin(angle * 9) + 0.22 * sin(angle * 15)
        # Retain part of the painted outer halo, even in the dark phase.
        dim = 0.61 + 0.36 * smooth(self.y / self.h, 0.31, 0.90)
        gain = (wake * 1.14 * dim - dim) * min(1, s)
        frame = self.image + self.glow * gain[..., None]
        trail = self.track * wake * fading * (0.25 + 0.79 * (1 - smooth(dist, 0, 0.24)))
        frame += (trail * (1 + 0.22 * pulse) * s)[..., None] * self.ice
        look = int(np.clip(front * self.h, 0, self.h - 1))
        x = int(np.clip(self.path[look], 0, self.w - 1))
        y = float(self.occlusion[look, x])
        glow = smooth(front, -0.045, 0.04) * (1 - smooth(front, 0.92, 1.014))
        self._spark(
            frame,
            self.path,
            front,
            s * (1.30 + pulse * 0.30) * glow,
            1.02,
            self.ice,
            0.12 + 0.88 * self.occlusion,
        )
        # A passing light softly illuminates the nearest edge of an occluding cloud.
        frame += (
            np.exp(-((dist / 0.053) ** 2)) * self.aura * (1 - self.occlusion) * glow * s * (0.15 + y * 0.15)
        )[..., None] * self.ice
        if self.branch is not None:
            sec, start, end = self.branch
            head = front - 0.14 * (front - start)
            delta = head - self.y / self.h
            amount = smooth(head, start - 0.015, start + 0.04) * (1 - smooth(head, end - 0.02, end + 0.043))
            heat = self.secondary * smooth(delta, -0.005, 0.006) * (1 - smooth(delta, 0.02, 0.19))
            frame += (heat * amount * s)[..., None] * self.pink
            self._spark(
                frame,
                sec,
                head,
                s * 0.95 * amount,
                0.50,
                self.pink,
                1 - 0.20 * self.occlusion,
            )
        for t, drift, delay, radius, lifetime in self.fragments:
            elapsed = (p - t) / lifetime
            if not 0 < elapsed < 1:
                continue
            # The fragments coast and fall behind the leading light. Their
            # separation starts at zero and increases with elapsed time.
            fy = front - delay * elapsed * (1 - 0.18 * elapsed)
            if not 0.01 < fy < 0.99:
                continue
            row = fy * self.h
            col = float(np.interp(row, np.arange(self.h), self.path)) + drift * elapsed * u
            if not 0 <= col < self.w:
                continue
            vis = self.occlusion[min(self.h - 1, int(row)), int(col)]
            if vis < 0.1:
                continue
            fade = smooth(elapsed, 0, 0.16) * (1 - smooth(elapsed, 0.32, 1)) * s * vis
            pad = max(3, round(radius * u * 7))
            r = np.s_[
                max(0, int(row) - pad) : min(self.h, int(row) + pad + 1),
                max(0, int(col) - pad) : min(self.w, int(col) + pad + 1),
            ]
            tx, ty = self.x[r] - col, self.y[r] - row
            tangent = float(self.path[min(self.h - 1, int(row) + 1)] - self.path[int(row)])
            glow = np.exp(-((tx - ty * tangent) ** 2 + 0.32 * ty**2) / max(0.48, (radius * u) ** 2))
            frame[r] += glow[..., None] * fade * (self.ice + 63)
        shift = (
            (5.7 * np.sin(angle + 0.007 * self.y / u) + 1.64 * np.sin(2 * angle - 0.012 * self.y / u))
            * self.drift
            * u
            * s
        )
        return remap(
            frame,
            self.x - shift,
            self.y + u * s * 0.91 * cos(angle + 0.45) * self.drift,
        )
