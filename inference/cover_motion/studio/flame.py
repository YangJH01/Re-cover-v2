"""Buoyant plumes with turbulence attached to the base of the detected flame."""

from math import sin, tau

import cv2
import numpy as np

from ..planner import blur
from .core import Scene, kernel, remap, smooth


def firemask(image, guard):
    r, g, b = image.astype(np.float32).transpose(2, 0, 1)
    hot = ((r > 116) & (r - b > 80) & (r - g > 16) & (g - b > 23) & (r > 1.18 * g)) | (
        (r > 214) & (g > 167) & ((r + g) / 2 - b > 33)
    )
    return (hot & (guard < 0.2)).astype("uint8")


def flame_sources(s):
    hot = firemask(s.image, s.guard)
    if not 0.00042 < hot.mean() < 0.21:
        return []
    u = s.unit
    _n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(hot, cv2.MORPH_CLOSE, kernel(3 * u))
    )
    candidates = []
    for i in np.argsort(-stats[1:, 4]) + 1:
        x, y, w, h, area = map(int, stats[i])
        if area < 0.00045 * hot.size or h < 12 * u or w < 6 * u or w > 3 * h:
            continue
        if y < 2 * u or x < 1 or x + w == hot.shape[1]:
            continue
        # Suppress isolated warm pigments against an equally warm field.
        mask = (labels == i).astype(np.uint8)
        candidates.append((mask, (x, y, w, h)))
        if len(candidates) == 3:
            break
    return candidates


class RisingNoise:
    """A vertically periodic field. Advecting a full height per lap closes the time seam."""

    def __init__(self, shape, cell_x, cell_y, seed):
        h, w = shape
        x = max(4, round(w / max(2.0, cell_x)))
        y = max(6, round(h / max(2.0, cell_y)))
        rng = np.random.default_rng(seed)
        data = rng.standard_normal((y, x)).astype(np.float32)
        yy, xx = np.indices(shape, np.float32)
        field = cv2.remap(data, xx * x / w, yy * y / h, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
        self.field = field / (field.std() + 1e-5)

    def at(self, p):
        offset = (p % 1) * len(self.field)
        i = int(offset)
        t = offset - i
        return cv2.addWeighted(
            np.roll(self.field, -i, axis=0), 1 - t, np.roll(self.field, -i - 1, axis=0), t, 0
        )


class FlameScene(Scene):
    def __init__(self, s, strength, sources, *, candle=False):
        super().__init__(s.image, strength, "rising-fire", s.guard)
        self.candle = candle
        self.warm = np.array([1.0, 0.53, 0.17], np.float32)
        self.gold = np.array([1.0, 0.83, 0.36], np.float32)
        self.matte = np.maximum.reduce([m for m, _ in sources])
        # Advect the excess radiance instead of moving the silhouetted ground.
        hole = cv2.dilate(self.matte, kernel(max(1, 3 * self.unit)))
        fill = cv2.inpaint(self.image, hole, max(2, round(4 * self.unit)), cv2.INPAINT_NS)
        excess = np.maximum(self.image.astype(np.float32) - fill, 0.0)
        self.emission = (
            excess
            * np.maximum(self.matte, blur(hole.astype(np.float32), max(0.6, 2.5 * self.unit)))[..., None]
        )
        self.plate = self.image - self.emission
        self.plumes = []
        self.sparks = []
        u = self.unit
        for i, (mask, (x, y, w, h)) in enumerate(sources):
            dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
            scale = min(1.0, 0.095 * (w + h) / (18 * u))
            emit = np.exp(-dist / (max(1.0, u * 41 * scale)))
            region = (
                slice(max(0, y - round(65 * u * scale)), min(self.h, y + h + round(20 * u * scale))),
                slice(max(0, x - round(47 * u * scale)), min(self.w, x + w + round(47 * u * scale))),
            )
            dy = (self.y[region] - y) / max(h, 1)
            lift = 1.0 - smooth(dy, 0.21, 1)
            flame = mask[region].astype(np.float32)
            bright = blur(flame, max(0.8, scale * u * 5.5))
            heat = blur(flame, max(2.0, scale * u * 16))
            reach = 1.0 - smooth(dist[region], 4 * u * scale, 32 * u * scale)
            reach *= 1 - smooth(dy, 0.87, 1.10)
            power = (0.30 + lift * 0.70) * reach * strength * u * scale
            power *= 0.87 + 0.27 * s.motion[region]
            if candle:
                # On a wick the flame leans as a single tongue. The base
                # remains attached while the tip reacts to long, gentle gusts.
                power = strength * min(0.16 * h, 0.44 * w) * reach * (1 - smooth(dy, -0.18, 0.89))
            self.control = np.maximum(self.control, emit)
            turbulence = (
                []
                if candle
                else [
                    RisingNoise(power.shape, ax * scale * u, ay * scale * u, 7713 + i * 4 + j)
                    for j, (ax, ay) in enumerate([(36, 49), (15, 24), (7, 14), (4, 9)])
                ]
            )
            self.plumes.append((region, power, heat, bright, dy, turbulence))
            if candle:
                continue
            # Each spark has its own lifespan and launch point on the painted surface.
            rng = np.random.default_rng(913 + i)
            yy, xx = np.nonzero(mask)
            keep = np.flatnonzero(yy < y + 0.62 * h)
            if not keep.size:
                continue
            for _ in range(int(10 + 41 * scale)):
                j = rng.choice(keep)
                self.sparks.append(
                    (
                        rng.random(),
                        float(xx[j]),
                        float(yy[j]),
                        rng.uniform(21, 58) * scale * u,
                        rng.uniform(62, 155) * u * scale,
                        rng.uniform(0.12, 0.29),
                        rng.random() * tau,
                        rng.uniform(0.56, 1.84) * u * scale,
                    )
                )
        self.exposure = blur(self.control, max(u * 6, 1)) * (0.64 + 0.33 * s.color)
        self.cloud = smooth(s.field("cloud"), 0.31, 0.73) * smooth(s.field("sky"), 0.3, 0.63)
        if candle:
            self.cloud.fill(0)
        self.cloud *= 1 - smooth(self.control, 0.07, 0.33)
        self.sky_shift = (0.27 + np.cos(self.y / self.h * 5) * 0.55) * self.cloud
        self.extra = {"clouds": self.cloud, "emission": self.exposure}
        self.info = {"plumes": len(sources), "embers": len(self.sparks)}

    def _embers(self, frame, p):
        for t, x0, y0, drift, d, lifetime, phi, r in self.sparks:
            age = (p - t) % 1 / lifetime
            if age >= 1:
                continue
            x = x0 + drift * age * (sin(phi) + 0.32 * sin(tau * age + phi))
            y = y0 - d * (1.25 * age - 0.25 * age * age)
            ix, iy = round(x), round(y)
            radius = max(2, round(r * 2.65))
            if not (radius < ix < self.w - radius and radius < iy < self.h - radius):
                continue
            gain = smooth(age, 0, 0.15) * (1 - smooth(age, 0.41, 1)) * self.strength
            coords = np.arange(-radius, radius + 1, dtype=np.float32)
            sq = ((coords[None, :] + ix - x) ** 2 + 0.53 * (coords[:, None] + iy - y) ** 2) / max(0.36, r * r)
            spot = 147 * np.exp(-sq * 1.79) + 40 * np.exp(-sq * 0.35)
            frame[iy - radius : iy + radius + 1, ix - radius : ix + radius + 1] += (
                self.gold * (gain * spot)[..., None]
            )

    def draw(self, p, angle):
        u = self.strength * self.unit
        dx = u * (self.cloud * (4.65 * sin(angle)) + 0.94 * self.sky_shift * sin(2 * angle))
        dy = u * self.cloud * (0.97 * sin(angle + 0.31))
        light = np.zeros_like(self.x)
        hot = np.zeros_like(self.x)
        # Stagger the thermal pulses so their maximum slopes do not coincide at the seam.
        wave = 0.48 * sin(7 * angle + 0.64) + 0.23 * sin(12 * angle + 2.94) + 0.14 * sin(19 * angle - 1.37)
        rgb = remap(self.plate, self.x - dx, self.y - dy)
        plume = self.emission.copy()
        for i, (roi, power, heat, bright, altitude, fields) in enumerate(self.plumes):
            if self.candle:
                phase = 3 * angle + 1.63 * i + 0.9 * altitude
                gust = (
                    0.63 * np.sin(phase) + 0.26 * np.sin(2 * phase + angle) + 0.11 * np.cos(4 * phase - angle)
                )
                sx = self.x[roi] - power * gust
                sy = self.y[roi] + power * (0.4 * wave + 0.25 * np.sin(phase + angle))
                plume[roi] = remap(self.emission, sx, sy)
                light[roi] += heat * (0.24 * wave + 0.18 * gust)
                continue
            curl = fields[0].at(p)
            tongue = fields[1].at(2 * p)
            eddy = fields[2].at(2 * p)
            fine = fields[3].at(3 * p)
            gust = np.sin(altitude * tau + angle * 3 + 0.42 * curl)
            sx = self.x[roi] - power * (5.4 * gust + 3.8 * curl + 2.35 * tongue + 0.72 * eddy)
            sy = self.y[roi] - power * (2.7 * curl + 2.42 * eddy + 0.98 * fine + wave * 2.2)
            plume[roi] = remap(self.emission, sx, sy)
            pattern = 0.26 * curl + 0.21 * tongue + 0.30 * eddy + 0.13 * fine
            light[roi] += heat * (0.52 * pattern + 0.24 * wave)
            hot[roi] += smooth(pattern, 0.12, 1.0) * bright
        flicker = (0.036 + 0.098 * wave) * self.exposure
        rgb *= (1 + self.strength * flicker)[..., None]
        rgb += plume * np.maximum(0.18, 1 + self.strength * (0.30 * light + 0.052 * wave))[..., None]
        rgb += (self.strength * (0.46 + wave * 0.38) * self.exposure)[..., None] * self.warm * 29
        rgb += self.strength * (light[..., None] * self.warm * 37 + hot[..., None] * self.gold * 57)
        self._embers(rgb, p)
        return rgb
