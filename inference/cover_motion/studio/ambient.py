"""Route the remaining scene families and preserve rigid areas when evidence is weak."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur
from .core import Scene, remap, smooth
from .flame import FlameScene, flame_sources
from .graphics import CurrentScene, DiscScene, SpectrumScene, disk, spectrum
from .painting import GlintScene, QuillScene, ShaftScene, bright_opening, speckle_mask
from .transport import TransportScene, identify_flow
from .water import SwellScene, TideScene


class AtmosphereScene(Scene):
    """Prefer foliage, cloud drift and changing illumination over bending rigid silhouettes."""

    def __init__(self, s, strength):
        super().__init__(s.image, strength, "atmosphere", s.guard)
        x, y = self.x / self.w, self.y / self.h
        rigid = np.maximum.reduce([s.field(k) for k in ("building", "face", "type", "mountain")])
        available = (1 - smooth(rigid, 0.14, 0.49)) * (1 - self.guard)
        self.wind = smooth(s.field("foliage"), 0.24, 0.73) * available
        self.wind *= 0.32 + 0.68 * s.motion
        self.cloud = smooth(s.field("sky"), 0.28, 0.67) * smooth(s.field("cloud"), 0.10, 0.41) * available
        self.cloud *= 1 - smooth(s.field("sun"), 0.22, 0.60)
        self.light = (0.17 + 0.78 * s.color) * (1 - self.guard) * (1 - smooth(s.field("face"), 0.15, 0.46))
        self.flow = None
        if s.score("fluid", "abstract", "line") > 0.26 and s.peak("face") < 0.25:
            self.flow = s.motion * available
        self.control = np.maximum.reduce([self.wind, self.cloud, 0.42 * self.light])
        if self.flow is not None:
            self.control = np.maximum(self.control, self.flow)
        self.phase = tau * (1.31 * x - 0.60 * y)
        self.drift = tau * (0.37 * x + 0.73 * y)
        lum = self.image.mean(2, dtype=np.float32)
        self.haze = blur(self.image * smooth(lum, 112, 211)[..., None], max(self.unit * 6.0, 1.0))
        self.extra = {"clouds": self.cloud, "leaves": self.wind}

    def draw(self, p, angle):
        u = self.unit * self.strength
        oscillate = np.sin(self.phase - 2 * angle)
        billow = np.cos(self.drift - angle)
        dx = self.wind * (4.2 * oscillate + 1.6 * billow) + self.cloud * (11 * sin(angle) + 2.3 * oscillate)
        dy = self.wind * (1.83 * np.cos(self.phase - angle) + 0.91 * sin(3 * angle)) + self.cloud * (
            1.78 * cos(angle)
        )
        if self.flow is not None:
            dx += self.flow * (4.1 * billow + 2.79 * oscillate)
            dy += self.flow * (3.86 * np.sin(self.drift - angle) - 1.7 * oscillate)
        dx, dy = self.steer(dx, dy, 0.34)
        rgb = remap(self.image, self.x - dx * u, self.y - dy * u).astype(np.float32)
        gain = self.strength * self.light
        rgb *= (1 + gain * (0.087 * billow + 0.041 * oscillate))[..., None]
        rgb += self.haze * (gain * (0.058 + 0.14 * np.sin(self.phase + angle)))[..., None]
        return rgb


def ambient(s, strength):
    im = s.image
    if s.score("prism") > 0.30 or not s.context:
        spec = spectrum(im)
        if spec is not None:
            return SpectrumScene(s, strength, spec)
    if s.score("sphere", "fluid") > 0.29 and s.score("line", "abstract", "fluid") > 0.10:
        sphere = disk(im, metal=True)
        if sphere is not None:
            return CurrentScene(s, strength, sphere)
    if s.score("circle", "sun") > 0.27 or s.peak("sun") > 0.55:
        shape = disk(im)
        if shape is not None:
            return DiscScene(s, strength, shape)
    if s.score("feather") > 0.60 and s.peak("feather") > 0.10:
        return QuillScene(s, strength)
    has_window = s.score("window") > 0.29 or (s.peak("window") > 0.41 and s.score("building") > 0.30)
    if has_window and s.score("sand", "light", "building") > 0.28:
        opening = bright_opening(s)
        if opening is not None:
            return ShaftScene(s, strength, opening)
    if s.score("fire") > 0.27 or (s.peak("fire") > 0.49 and s.score("abstract") < 0.25):
        flames = flame_sources(s)
        if flames:
            return FlameScene(s, strength, flames)
    drift = identify_flow(s)
    if drift is not None:
        return TransportScene(s, strength, *drift)
    v = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    if s.score("waves") > 0.57 and s.peak("water") < 0.44:
        return SwellScene(s, strength)
    if v.mean() > 211 and 4 < v.std() < 41 and s.score("fluid", "waves") > 0.20:
        return SwellScene(s, strength, pale=True)
    if s.peak("water") > 0.43 and (s.score("water", "waves", "lake") > 0.06 or s.peak("water") > 0.65):
        return TideScene(s, strength)
    if s.peak("building") < 0.47 and (
        s.score("abstract", "glow", "stars", "space") > 0.33 or s.peak("light") > 0.54
    ):
        mask = speckle_mask(s)
        if 0.0004 < mask.mean() < 0.037 and cv2.connectedComponents(mask)[0] > 4:
            return GlintScene(s, strength, mask)
    return AtmosphereScene(s, strength)
