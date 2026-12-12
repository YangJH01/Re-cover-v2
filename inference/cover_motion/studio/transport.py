"""Continuous movement along a learned axis in smoke, long streams and hot liquid."""

from math import sin, tau

import numpy as np

from inference.motion_field import FlowField

from ..planner import blur
from .core import Scene, patch, remap, smooth
from .flame import RisingNoise


def identify_flow(s):
    """Use the scene to resolve the sign of the otherwise undirected patch axes."""
    plume = s.score("smoke") > 0.35 and s.peak("smoke") > 0.13
    if s.source == "student":
        plume = s.peak("smoke") > 0.18 and (
            s.score("smoke") > 0.78 or (s.score("smoke") > 0.21 and s.peak("building") > 0.55)
        )
    if plume and s.peak("sky") > 0.41:
        air = smooth(s.field("sky"), 0.21, 0.59)
        buildings = smooth(s.field("building"), 0.10, 0.36)
        smoke = smooth(s.field("smoke"), 0.07, max(0.18, s.peak("smoke")))
        sky = smoke * air * (1 - buildings) * (1 - s.guard)
        if np.mean(sky > 0.45) > 0.024:
            return "rising-smoke", sky, (0.34, -1.0)
    if s.score("drop", "falls") > 0.30 and s.peak("falls") > 0.28:
        water = smooth(s.field("falls"), 0.13, max(0.25, s.peak("falls") * 0.88))
        # Hair or bright sky can otherwise create an unphysical waterfall.
        falling = water * (1 - smooth(s.field("face"), 0.065, 0.34)) * (1 - s.guard)
        if np.mean(falling > 0.5) > 0.015:
            return "cascade", falling, (0.0, 1.0)
    # Orange skies and reflections often dominate a seascape's palette.
    # Do not infer a stream of hot pigment from color alone.
    if s.peak("water") > 0.43 and s.score("water", "waves", "lake") > 0.60:
        return None
    if s.score("fire", "fluid") > 0.60 and s.score("fluid") > 0.19:
        r, _g, b = s.image.astype(np.float32).transpose(2, 0, 1)
        red = smooth(r - b, 49, 151) * smooth(r, 104, 205)
        if (red > 0.65).mean() > 0.215:
            liquid = blur(red, max(0.75, 5 * s.unit)) * (1 - smooth(s.field("figure"), 0.14, 0.38))
            liquid *= 1 - s.guard
            return "molten", liquid, (1.0, 0.27)


class TransportScene(Scene):
    """Move the diffuse colour and the fine texture at distinct spatial scales."""

    def __init__(self, s, strength, kind, mask, bearing):
        super().__init__(s.image, strength, kind, s.guard)
        h, w = self.h, self.w
        u = self.unit
        dx, dy = bearing
        orient = np.hypot(dx, dy)
        dx /= orient
        dy /= orient
        bend = 0.0
        if s.axes is not None:
            a, b = [patch((w, h), blur(z, 1.08)) for z in s.axes]
            # Project onto a smooth tangent. A vector nearly normal to the desired
            # motion is attenuated instead of being flipped discontinuously.
            bend = (b * (dx * dx - dy * dy) - 2 * a * dx * dy).clip(-0.67, 0.67)
        field_x = dx - dy * bend
        field_y = dy + dx * bend
        speed, rate, texture = {
            "rising-smoke": (41, 2, 2.3),
            "cascade": (46, 3, 1.15),
            "molten": (31, 2, 1.8),
        }[kind]
        self.rate = rate
        self.matte = (mask > 0.43).astype(np.uint8)
        self.control = blur(mask, max(0.67, 3.25 * u))
        self.control *= 1 - self.guard
        scale = u * strength * speed * self.control * (0.6 + 0.59 * s.motion)
        phase = (
            0.50
            + 0.27 * np.sin(self.x / u * 0.04 + self.y / u * 0.025)
            + 0.19 * np.cos(self.x / u * 0.025 - self.y / u * 0.035)
        )
        self.flow = FlowField(field_x * scale, field_y * scale, phase_mix=phase)
        self.base = blur(self.image.astype(np.float32), max(0.5, texture * u))
        self.fine = self.image - self.base
        self.gain = self.control * (0.73 + 0.44 * s.color)
        cell_x, cell_y = {"cascade": (3, 15), "molten": (14, 6), "rising-smoke": (20, 25)}[kind]
        self.level = RisingNoise((h // 2, w // 2), max(2, cell_x * u), max(4, cell_y * u), 137)
        self.phase = tau * (self.x / w * 3.31 + self.y / h * 2.74)
        self.info = {"cycles": rate}
        self.extra = {"transport": self.control}

    def draw(self, p, angle):
        u = self.unit * self.strength
        direction = -1 if self.name == "cascade" else 1
        turbulence = patch((self.w, self.h), self.level.at(direction * p))
        crest = np.sin(self.phase - 2 * angle + turbulence * 0.38)
        slow = np.cos(0.54 * self.phase - angle)
        if self.name == "cascade":
            dx = self.control * (0.84 * slow + 0.64 * crest)
            dy = self.control * (3.78 * crest + 1.6 * turbulence)
            pulse = self.gain * (0.034 * crest + 0.076 * turbulence + 0.01 * sin(3 * angle))
        elif self.name == "molten":
            dx = self.control * (2.32 * crest + 1.38 * turbulence)
            dy = self.control * (1.68 * slow + 0.95 * crest)
            pulse = self.gain * (0.055 * crest + 0.031 * turbulence)
        else:
            dx = self.control * (3.47 * slow + 1.37 * crest)
            dy = self.control * (2.62 * crest + 2.14 * turbulence)
            pulse = self.gain * (0.049 * slow + 0.066 * turbulence)
        rgb = self.flow.render(self.base, self.rate * p)
        # Keep high-frequency pigment crisp even at the maximum overlap of the two flows.
        rgb += (self.base - rgb) * (0.33 if self.name == "molten" else 0.16)
        rgb += remap(self.fine, self.x - dx * u, self.y - dy * u)
        rgb *= (1 + self.strength * pulse)[..., None]
        return rgb
