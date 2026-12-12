"""Layered illustrated swells and perspective surface waves on painted water."""

from math import sin, tau

import cv2
import numpy as np

from ..planner import blur
from .core import Scene, advect, biggest, kernel, patch, smooth
from .planes import relief


def inset(image):
    """Detect a rectangular painting on a flat paper margin, leaving the paper still."""
    h, w = image.shape[:2]
    u = min(w, h) / 640
    corners = image[:: h - 1, :: w - 1].reshape(-1, 3)
    ref = np.median(corners, axis=0).astype(np.float32)
    if np.abs(corners - ref).max() > 18:
        return
    different = np.abs(image - ref).max(2) > 31
    interior = biggest(cv2.morphologyEx(different.astype(np.uint8), cv2.MORPH_CLOSE, kernel(max(1, u * 3))))
    x, y, cw, ch = cv2.boundingRect(interior)
    if not (0.12 < interior.mean() < 0.89 and interior.sum() > 0.92 * cw * ch):
        return
    if min(x, y, w - x - cw, h - y - ch) < min(w, h) * 0.012:
        return
    return x, y, cw, ch


class TideScene(Scene):
    """Keep the distant shore in place while closer wave fronts get longer and taller."""

    def __init__(self, s, strength):
        super().__init__(s.image, strength, "tide", s.guard)
        u = self.unit
        h, w = self.h, self.w
        water, sky, trees, building = (s.field(n) for n in ("water", "sky", "foliage", "building"))
        self.shore = False
        base = smooth(water, 0.13, max(0.31, 0.80 * s.peak("water")))
        upper = int(np.argmax(np.mean(base, axis=1) > 0.11))
        self.margin = np.ones_like(base)
        rect = inset(self.image)
        if rect:
            x, y, cw, ch = rect
            rim = np.minimum.reduce([self.x - x, x + cw - 1 - self.x, self.y - y, y + ch - 1 - self.y])
            self.margin = smooth(rim, 2 * u, 22 * u)
        # An expansive horizon can also be a strong horizontal edge in the original painting.
        if sky.mean() > 0.19 and water.mean() > 0.15 and trees.mean() < 0.10 and rect is None:
            gray = cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gradient = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            line = np.minimum(np.abs(gradient), 90).mean(1)
            prior = sky.mean(1) - water.mean(1)
            edge = int(np.argmin(np.abs(prior)))
            window = np.exp(-(((np.arange(h) - edge) / (0.052 * h)) ** 2))
            horizon = int(np.argmax(line * window))
            if 0.13 * h < horizon < 0.89 * h:
                upper = horizon
                base = np.maximum(base, 0.72 * (1 - smooth(sky, 0.12, 0.48)))
                base *= smooth(self.y, upper, upper + u * 26)
                self.shore = True
        hard = np.maximum.reduce([building, trees * 0.88, s.field("figure")])
        self.water = base * (1 - smooth(hard, 0.20, 0.56)) * self.margin * (1 - self.guard)
        self.breeze = smooth(trees, 0.32, 0.71) * (1 - base) * self.margin
        self.breeze *= 1 - smooth(building, 0.06, 0.25)
        self.cloud = smooth(sky, 0.23, 0.67) * smooth(s.field("cloud"), 0.14, 0.52)
        self.cloud *= self.margin * (1 - smooth(s.field("sun"), 0.165, 0.45)) * (1 - base)
        self.cloud *= 1 - smooth(hard, 0.10, 0.35)
        if self.shore:
            self.cloud *= 1 - smooth(self.y, upper - 45 * u, upper)
        self.angle = 0
        self.wavefronts(upper)
        self.illumination = s.field("light") * s.color
        self.amp = self.water * (0.69 + 0.45 * s.motion) * u * strength * (0.37 + self.depth)
        self.wind = tau * (2 * self.x / w + 0.76 * self.y / h)
        self.reflection = 0.32 + 0.68 * s.color
        self.extra = {"water": self.water, "foliage": self.breeze, "clouds": self.cloud}
        self.control = np.maximum.reduce([self.water, self.cloud * 0.56, self.breeze * 0.44])
        self.info = {"shore": upper if self.shore else None, "inset": rect}
        self.raft = None
        if s.depth is not None and s.peak("figure") > 0.20 and s.peak("sky") > 0.5:
            group, _, _ = relief(s)
            x, y, b, c = cv2.boundingRect(group)
            if (
                0.004 < group.mean() < 0.18
                and min(x, y, w - x - b, h - y - c) > 0.03 * min(w, h)
                and s.field("figure")[group > 0].mean() > 0.085
                and y + c > upper
            ):
                self.carry(group)

    def wavefronts(self, upper, wet=None):
        h, w = self.h, self.w
        # Perspective from the shore to the viewer. Multi-scale sine trains travel at different rates.
        yy, xx = np.indices((h // 2, w // 2), np.float32)
        xx /= w // 2
        yy /= h // 2
        if wet is not None and self.angle:
            # Project the wave trains onto the sloping water plane in pixel
            # units. Estimate near and far limits from its visible extent.
            c, d = map(float, (np.cos(self.angle), np.sin(self.angle)))
            yy, xx = (c * yy - d * xx * w / h), (c * xx + d * yy * h / w)
            region = cv2.resize(wet, (w // 2, h // 2), interpolation=cv2.INTER_AREA) > 0.45
            if not region.any():
                self.angle = 0
                return self.wavefronts(upper)
            lo, hi = np.percentile(yy[region], [0.5, 99.5])
            z = np.clip((yy - float(lo)) / max(0.24, float(hi - lo)), 0, 1)
        else:
            z = ((yy - upper / h) / max(0.24, 1 - upper / h)).clip(0, 1)
        z = 0.10 + 0.90 * z
        self.depth = patch((w, h), z)
        phase = np.log1p(4 * z)
        self.a = tau * (0.73 * xx + phase * 4.48 + 0.09 * np.sin(tau * (1.9 * xx + yy)))
        self.b = tau * (phase * 7.21 - 1.7 * xx + 0.11 * np.cos(tau * (4 * xx - 2 * yy)))
        self.c = tau * (phase * 12.13 + 0.64 * xx + 0.41 * np.sin(tau * (2.31 * xx + 0.30 * yy)))
        self.d = tau * (phase * 1.82 - 0.26 * xx + 0.18 * np.cos(tau * (1.6 * xx + yy)))

    def carry(self, group):
        # Maintain a coherent pose on a moving surface. Motion dies
        # away in the surrounding water instead of bending the oar.
        x, y, b, c = cv2.boundingRect(group)
        distance = cv2.distanceTransform(1 - group, cv2.DIST_L2, 5)
        self.raft = (1 - smooth(distance, 4 * self.unit, (24 + 15 * self.strength) * self.unit)) * (
            1 - self.guard
        )
        self.cx, self.cy = x + b * 0.5, y + c * 0.70
        self.control = np.maximum(self.control, self.raft)
        self.extra["rider"] = self.raft
        self.name = "afloat"

    def draw(self, p, angle):
        u = self.strength * self.unit
        a = np.sin(self.a - 3 * angle)
        b = np.sin(self.b - 4 * angle + 0.38 * a)
        c = np.sin(self.c - 5 * angle + 0.75 * b)
        d = np.sin(self.d - angle + 0.28 * a)
        size = (self.w, self.h)
        dx = patch(size, 3.3 * d + 1.3 * b - 0.65 * c) * self.amp
        dy = patch(size, 1.83 * a + 0.80 * b + 0.48 * c + 1.49 * d) * self.amp
        if self.angle:
            c, d = map(float, (np.cos(self.angle), np.sin(self.angle)))
            dx, dy = c * dx - d * dy, d * dx + c * dy
        dx += u * self.breeze * (2.05 * np.sin(self.wind - 2 * angle) + 0.84 * sin(3 * angle))
        dx += u * self.cloud * (8.5 * sin(angle) + 2.17 * np.cos(0.41 * self.wind + 2 * angle))
        dy += u * self.cloud * 1.9 * sin(angle + 0.58)
        dx, dy = self.steer(dx, dy, 0.19)
        if self.raft is not None:
            roll = self.strength * (0.032 * sin(angle + 0.27) + 0.018 * sin(2 * angle - 1.57))
            tx = u * (3.5 * sin(angle) - 1.14 * sin(2 * angle)) - (self.y - self.cy) * roll
            ty = u * (5.8 * sin(2 * angle - 0.68) + 2.33 * sin(angle)) + (self.x - self.cx) * roll
            dx += self.raft * (tx - dx)
            dy += self.raft * (ty - dy)
        result = advect(self.image, self.x, self.y, dx, dy, self.strength).astype(np.float32)
        normals = patch(size, 0.51 * a + 0.32 * b + 0.24 * c)
        diffuse = 1 + 0.082 * normals * self.water * self.strength + 0.046 * self.illumination * sin(angle)
        result *= diffuse[..., None]
        facets = smooth(normals, 0.61, 0.97) * self.water * self.reflection * 22 * self.strength
        result += facets[..., None] * np.array([1.0, 0.95, 0.85], np.float32)
        return result


class SwellScene(Scene):
    """Roll printed crests coherently while holding isolated captions and the paper margin."""

    def __init__(self, s, strength, pale=False):
        super().__init__(s.image, strength, "rolling-ink" if pale else "graphic-waves", s.guard)
        h, w = self.h, self.w
        u = self.unit
        x, y = self.x / w, self.y / h
        f = self.image.astype(np.float32)
        light = f.mean(2)
        bg = float(np.percentile(light, 94))
        paint = light < (bg - (8 if pale else 31))
        layer = cv2.dilate(paint.astype(np.uint8), kernel(max(1, 5 * u)))
        body = biggest(layer)
        reach = blur(cv2.dilate(body, kernel(12 * u)).astype(np.float32), max(0.6, 13 * u))
        dist = cv2.distanceTransform((self.guard < 0.10).astype(np.uint8), cv2.DIST_L2, 5)
        support = smooth(dist, 0, 42 * u) * reach
        if pale:
            support *= 0.65 + 0.35 * s.motion
        else:
            support *= 0.74 + 0.32 * s.motion
        self.control = support
        self.rise = tau * (x * 1.08 + 0.42 * y)
        self.roll = tau * (1.56 * x - 0.96 * y)
        self.ripple = tau * (x * 2.61 + 1.45 * y)
        self.amp = support * u * strength * (0.60 + 0.54 * smooth(y, 0.24, 0.86))
        self.top = 1 - smooth(y, 0.38, 0.92)
        self.pale = pale
        self.bg = bg
        self.extra = {"wave_support": support}
        self.matte = body

    def draw(self, p, angle):
        main = self.rise - 2 * angle
        wave = self.roll - angle
        short = self.ripple - 3 * angle
        dx = self.amp * (8.2 * np.cos(main) + 3.65 * np.sin(wave) + 1.78 * np.cos(short))
        dy = self.amp * ((7.65 + 2.38 * self.top) * np.sin(main) + 3.87 * np.cos(wave) + 1.64 * np.sin(short))
        dx, dy = self.steer(dx, dy, 0.17)
        rgb = advect(self.image, self.x, self.y, dx, dy, self.strength).astype(np.float32)
        # Shade the ink, leaving the unprinted paper at its original brightness.
        tint = 0.080 if not self.pale else 0.34
        glint = self.control * (0.65 * np.cos(main) + 0.35 * np.sin(short))
        rgb += (self.bg - rgb) * glint[..., None] * (tint * self.strength)
        return rgb
