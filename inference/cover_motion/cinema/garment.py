"""Drape anchored at the shoulders, optionally above a separate water surface."""

from math import sin, tau

import cv2
import numpy as np

from ..studio.core import Scene, kernel, remap, smooth
from .matting import matte
from .objects import clean, over
from .select import find, has
from .shore import shore
from .weather import WeatherScene


class GarmentScene(Scene):
    def __init__(self, s, strength, part, parts, fill):
        super().__init__(s.image, strength, "drape", s.guard)
        u = self.unit
        cloth = clean(part.mask, u)
        self.plate, self.rgba = matte(s.image, cloth, fill)
        self.matte = self.cutout = cloth
        left, top, width, height = cv2.boundingRect(cloth)
        # Above a waist or a shoulder the material is supported. Only the lower
        # section accumulates lateral travel and changing fold normals.
        along = ((self.y - top) / height).clip(0, 1)
        across = (self.x - left) / width
        self.free = smooth(along, 0.27 if has(part, "dress robe") else 0.12, 1.04)
        self.delay = 1.83 * along
        self.fold = tau * (across * 1.75 + 0.12 * along)
        self.bias = (across - 0.5).clip(-0.6, 0.6)
        self.speed = min(1.3, max(0.35, height / (435 * u)))
        self.weight = float(0.8 + 0.41 * s.motion[cloth > 0].mean())
        self.control = self.free * self.rgba[:, :, 3]
        self.back = shore(s, parts, strength)
        self.info["parts"] = [part.label]
        if self.back is not None:
            # Use the clean plate so the surface cannot drag a second silhouette.
            self.back.image = self.plate
            self.control = np.maximum(self.control, self.back.control * (1 - cloth))
            self.extra.update(self.back.extra)
            self.info["backdrop"] = self.back.name
            self.info["parts"].extend(self.back.info["parts"])
        elif find(parts, "tree branch cloud clouds") and s.peak("sky") > 0.36:
            self.back = WeatherScene(s, strength, parts, "canopy")
            self.back.back = self.plate
            self.control = np.maximum(self.control, self.back.control * (1 - cloth))
            self.extra.update(self.back.extra)
            self.info["backdrop"] = self.back.name
        # Where the illustration runs off the page, damp only the normal component.
        self.rim = smooth(self.h - 1 - self.y, 0, max(5, 31 * u))
        self.side = smooth(np.minimum(self.x, self.w - 1 - self.x), 0, 42 * u)
        self.extra["drape"] = self.free * cloth

    def draw(self, p, a):
        gain = self.strength * self.weight
        scale = self.unit * self.speed * self.free * gain
        swing = np.sin(a - self.delay) + 0.38 * np.sin(2 * a - 1.25 * self.delay + 0.8)
        crest = self.fold - 2 * a + self.delay
        billow = np.sin(crest + 0.54 * swing)
        flutter = np.cos(1.78 * self.fold - 3 * a + self.delay)
        dx = scale * (11.6 * swing + 2.8 * billow + 0.82 * flutter) * self.side
        # A swinging hem rises slightly at the extremes of its arc.
        dy = (
            scale
            * (self.bias * 4.6 * sin(a - 1.3) + 1.7 * billow - 1.4 * swing**2 + 0.8 * flutter)
            * self.rim
        )
        cloth = remap(self.rgba, self.x - dx, self.y - dy, clear=True)
        normals = (0.068 * np.cos(crest) + 0.026 * flutter) * self.free
        cloth[:, :, :3] *= (1 + gain * normals)[..., None]
        back = self.back.draw(p, a) if self.back is not None else self.plate
        return over(back, cloth)


def garment(s, parts, strength, fill):
    candidates = find(parts, "dress skirt robe veil scarf shawl cape cloak gown cloth")
    if s.peak("apparel") < 0.18 and s.peak("fabric") < 0.24:
        return None
    h, w = s.image.shape[:2]
    for item in sorted(candidates, key=lambda r: -r.mask.sum().item()):
        if item.quality < 0.70 or item.action == "protect" or not 0.023 < item.mask.mean() < 0.51:
            continue
        x, y, a, b = cv2.boundingRect(item.mask)
        if b < max(0.18 * h, 0.58 * a) or s.guard[item.mask > 0].mean() > 0.25:
            continue
        if min(x, w - x - a) < 3 * s.unit and y < 0.05 * h:
            continue
        if cv2.countNonZero(cv2.erode(item.mask, kernel(max(1, 4 * s.unit)))) < 100:
            continue
        return GarmentScene(s, strength, item, parts, fill)
    return None
