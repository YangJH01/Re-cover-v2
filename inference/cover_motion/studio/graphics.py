"""Geometry and illumination operators for high-contrast graphic art."""

from math import cos, pi, sin, tau

import cv2
import numpy as np

from ..planner import blur
from .core import Scene, biggest, kernel, smooth


def disk(image, metal=False):
    """Locate a coherent disk or the bright cap of a metallic ball."""
    h, w = image.shape[:2]
    f = image.astype(np.float32)
    if metal:
        gray = f.mean(2)
        if np.mean(np.abs(blur(gray, max(1.0, min(w, h) * 0.003)) - gray)) < 12:
            return
        mask = (np.ptp(f, 2) < 21) & (gray > 33)
    else:
        corners = f[:: h - 1, :: w - 1].reshape(-1, 3)
        ref = np.median(corners, axis=0)
        if np.ptp(corners, axis=0).max() > 22:
            return
        mask = np.linalg.norm(f - ref, axis=2) > 47
    field = biggest(
        cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel(max(1, 0.003 * min(h, w))))
    )
    if not 0.008 < field.mean() < 0.76:
        return
    outline = cv2.findContours(field, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    (x, y), r = cv2.minEnclosingCircle(outline)
    fill = field.sum() / (pi * r * r)
    if min(h, w) * 0.064 < r < 0.47 * min(h, w) and fill > (0.42 if metal else 0.92):
        return x, y, r, field


def spectrum(image):
    """Confirm both the achromatic incident beam and a widening chromatic beam."""
    h, w = image.shape[:2]
    f = image.astype(np.float32)
    light = f.mean(2)
    if (light < 32).mean() < 0.70:
        return
    chroma = np.ptp(f, axis=2)
    rainbow = biggest((chroma > 64) & (light > 40))
    x, _y, width, height = cv2.boundingRect(rainbow)
    if width < w * 0.24 or height < 0.042 * h or x < 0.21 * w:
        return
    white = (light > 153) & (chroma < 35)
    ys, xs = np.nonzero(white[:, : round(0.45 * x)])
    if len(xs) < w * 0.12 or np.ptp(xs) < w * 0.14:
        return
    a, b = np.polyfit(xs, ys, 1)
    if np.median(np.abs(xs * a + b - ys)) > 0.012 * h:
        return
    axis = a * np.arange(w) + b
    corridor = abs(np.arange(h)[:, None] - axis[None, :]) < max(3, 0.01 * h)
    j = np.flatnonzero(np.any(white & corridor, axis=0))
    j = j[j < x]
    if not len(j):
        return
    gaps = np.flatnonzero(np.diff(j) > 0.012 * w)
    entry = int(j[gaps[0]] if len(gaps) else j[-1])
    if not 0.05 * w < x - entry < 0.35 * w:
        return
    return rainbow, axis.astype(np.float32), entry, x


class SpectrumScene(Scene):
    """Trace successive packets of light through a diffraction graphic."""

    def __init__(self, s, strength, shape):
        super().__init__(s.image, strength, "spectrum", s.guard)
        prism, line, entry, exit_x = shape
        w = self.w
        u = self.unit
        self.matte = prism
        gain = blur(prism.astype(np.float32), max(0.5, u * 1.4))
        self.prism = gain
        self.line = self.y - line[None, :]
        self.beam = (1 - smooth(self.x, entry - 3 * u, entry + 16 * u)) * np.exp(
            -((self.line / (u * 3.35)) ** 2)
        )
        self.diffuse = blur(self.beam, max(1, 7.5 * u))
        spread = smooth(self.x, entry, exit_x)
        self.delay = tau * (0.80 * self.x / w + 0.06 * spread)
        self.timing = float(self.delay[0, entry])
        self.refract = float(self.delay[0, exit_x])
        self.junction = np.exp(-(((self.x - entry) / u) ** 2 + (self.line / u) ** 2) / 298)
        self.junction += 0.36 * np.exp(-(((self.x - entry) / u) ** 2 + (self.line / u) ** 2) / 1460)
        self.cone = (
            (1 - spread)
            * smooth(self.x, entry - 6 * u, entry + 18 * u)
            * np.exp(-((self.line / (5 + 26 * spread) / u) ** 2))
        )
        self.rays = blur(self.image.astype(np.float32) * gain[..., None], max(0.75, 7.8 * u))
        self.glass = (1 - gain) * (1 - self.beam) * smooth(self.image.mean(2).astype(np.float32), 10, 102)
        self.edges = blur(self.glass, max(0.6, 5 * u))
        self.dispersion = (self.image[:, :, 0].astype(np.float32) - self.image[:, :, 2]) / 255
        self.control = np.maximum.reduce([gain, self.beam, 0.6 * self.glass])
        self.extra = {"beam": self.beam, "dispersion": self.prism}
        self.info = {"entrance": entry, "exit": exit_x}

    def draw(self, p, angle):
        t = 2 * angle
        s = self.strength
        flash = np.exp(4.4 * (cos(t - self.timing) - 1))
        focus = np.exp(3.7 * (cos(t - self.refract) - 1))
        packet = np.exp(10 * (np.cos(t - self.delay) - 1))
        wave = np.exp(3.4 * (np.cos(t - self.delay - 0.57 * self.dispersion) - 1))
        edge = np.sin(2 * self.delay - 3 * angle)
        light = (
            self.beam * (0.06 + 0.55 * packet)
            + self.diffuse * (0.09 + 1.5 * packet)
            + self.junction * (0.01 + 0.79 * flash)
            + self.cone * (0.07 + 0.33 * focus)
            + self.edges * (0.17 + 0.38 * focus)
        )
        gain = self.prism * (0.49 * wave - 0.16) + self.glass * (0.22 * edge + 0.21 * focus)
        rgb = self.image * (1 + s * gain[..., None])
        rgb += light[..., None] * np.array([159, 219, 255], np.float32) * s
        rgb += self.rays * (0.10 + 0.47 * wave + 0.14 * focus)[..., None] * s
        return rgb


class DiscScene(Scene):
    def __init__(self, s, strength, shape):
        super().__init__(s.image, strength, "solar-bands", s.guard)
        cx, cy, r, self.matte = shape
        x, y = (self.x - cx) / r, (self.y - cy) / r
        radius = np.hypot(x, y)
        self.control = smooth(1 - radius, 0, 0.022)
        self.phase = 1.82 * y + 0.62 * x
        self.amp = self.control * (0.80 + 0.20 * s.color)
        self.cx = cx
        self.cy = cy
        self.radius = r
        self.height = y
        self.halo = np.exp(-np.square((radius - 1) / 0.23)) * (1 - self.control)
        self.info = {"radius": round(r, 1)}

    def draw(self, p, angle):
        # Keep the outer rim fixed while each colored stratum follows the rising light.
        # Rescale each chord to the new latitude. A straight band stays straight,
        # including the endpoints where a vertical shift would expose the paper.
        v = self.height.clip(-1, 1)
        offset = (0.092 * sin(angle) + 0.025 * np.sin(v * 3 - 2 * angle)) * self.strength
        band = v + offset * (1 - v * v)
        factor = np.sqrt((1 - 2 * v * offset - offset * offset * (1 - v * v)).clip(0.1, 3))
        sx = self.cx + (self.x - self.cx) * factor
        sy = self.cy + band * self.radius
        rgb = cv2.remap(self.image, sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(
            np.float32
        )
        rgb = self.image + (rgb - self.image) * self.amp[..., None]
        dawn = np.cos(angle - self.phase * 0.72)
        glint = np.exp(3.6 * (np.cos(self.height * 2.85 + angle) - 1))
        change = self.amp * (dawn * 13 + glint * 18 - 3) + self.halo * (4.0 + 4 * sin(angle))
        rgb += self.strength * change[..., None] * np.array([1.0, 0.65, 0.27], np.float32)
        rgb[:, :, 2] -= self.strength * self.control * 11 * dawn
        return rgb


class CurrentScene(Scene):
    """Advect stripes around a floating metallic cap. Match displacement across the boundary."""

    def __init__(self, s, strength, shape):
        super().__init__(s.image, strength, "vortex", s.guard)
        cx, cy, r, metal = shape
        u = self.unit
        x, y = (self.x - cx) / r, (self.y - cy) / r
        distance = np.hypot(x, y)
        self.ball = 1 - smooth(distance, 0.86, 1.42)
        self.matte = metal
        self.xoff = x
        self.yoff = y
        self.spec = blur(metal.astype(np.float32), max(0.6, u * 1.3))
        self.eddies = (0.63 + 0.41 * s.motion) * smooth(y, -1.22, 0.81) * (1 - self.ball)
        self.main = 2.1 * y + 1.73 * x + 0.79 * np.sin(1.68 * y - 1.1 * x)
        self.fine = 4.7 * y - 2.3 * x + 1.34 * np.sin(0.8 * y + 1.84 * x)
        self.stripe = 1.34 * x + 1.77 * y
        self.lead = smooth(self.y / self.h, 0.065, 0.61) * (1 - self.ball) * (1 - smooth(y, -0.48, 0.02))
        self.control = (self.eddies + 0.42 * self.lead + 0.62 * self.ball).clip(0, 1)
        self.info = {"sphere": [round(z, 2) for z in (cx, cy, r)]}
        self.extra = {"turbulence": self.eddies}

    def draw(self, p, angle):
        u = self.unit * self.strength
        wave = np.sin(self.main - 2 * angle)
        curl = np.cos(self.fine - 3 * angle + 0.39 * wave)
        lift = 4.95 * sin(angle) + 1.11 * sin(2 * angle + 0.3)
        shift = 3.4 * cos(angle + 0.17)
        dx = (
            self.eddies * (4.9 * wave + 1.65 * curl)
            + self.ball * shift
            + self.lead * 2.45 * np.sin(self.stripe - angle)
        )
        dy = (
            self.eddies * (2.9 * np.cos(self.main - 2 * angle) - 1.5 * curl)
            + self.ball * lift
            + self.lead * 3.2 * np.sin(self.stripe - angle)
        )
        # Move the specular highlight over the curved metal, separately from its silhouette.
        dx += self.spec * (3.2 * sin(2 * angle - 0.65) + 1.2 * cos(angle))
        dy += self.spec * (1.75 * cos(2 * angle))
        rgb = cv2.remap(
            self.image, self.x - u * dx, self.y - u * dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        ).astype(np.float32)
        gleam = (self.xoff - 0.50 * cos(angle)) ** 2 + (self.yoff - 0.49 * sin(angle)) ** 2
        rgb += self.strength * (self.spec * 25 * np.exp(-gleam / 0.16))[..., None]
        rgb *= (
            1
            + self.strength
            * (0.06 * self.eddies * wave + 0.035 * self.lead * np.cos(self.stripe - 2 * angle))[..., None]
        )
        return rgb
