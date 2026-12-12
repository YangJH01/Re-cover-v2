"""Transport a group of connected silhouettes without reposing its limbs."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur
from ..studio.ambient import print_strokes
from ..studio.core import Scene, advect, kernel, smooth
from .objects import union
from .select import find


class SilhouetteScene(Scene):
    """A shared pose field over the subject, with a soft transition into the surrounding medium."""

    def __init__(self, s, strength, shapes, liquid):
        super().__init__(s.image, strength, "silhouette", print_strokes(s))
        u = self.unit
        mask = union(shapes)
        self.matte = mask
        y, x = np.nonzero(mask)
        self.cx, self.cy = float(x.mean()), float(y.mean())
        # Use one continuous velocity field at all points of contact. Cutting
        # sleeves, feet or joined hands into independent layers breaks a pose.
        outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        moving = 1 - smooth(outside, 3 * u, 54 * u)
        lettering = cv2.morphologyEx(np.uint8(s.guard > 0.14), cv2.MORPH_CLOSE, kernel(24 * u))
        safe = cv2.distanceTransform(1 - lettering, cv2.DIST_L2, 5)
        self.falloff = smooth(safe, 14 * u, 54 * u)
        self.pose = moving * self.falloff
        locks = find(shapes, "hair braid ribbon scarf hem")
        self.strands = np.zeros_like(self.pose)
        if locks:
            dist = cv2.distanceTransform(1 - union(locks), cv2.DIST_L2, 5)
            self.strands = (1 - smooth(dist, u, 18 * u)) * self.pose
        self.u = (self.x - self.cx) / self.w
        self.v = (self.y - self.cy) / self.h
        self.turn = self.u * 6.7 + self.v * 2.4
        self.crest = tau * (1.44 * self.u + 1.76 * self.v)
        self.shine = blur(s.color, max(1, 3 * u))
        self.wet = liquid
        self.gain = 0.84 + 0.40 * float(s.motion[mask > 0].mean())
        self.control = np.maximum(self.pose, self.falloff * self.shine * (0.29 if liquid else 0.13))
        self.extra = {"connected": self.pose, "loose": self.strands}
        self.info = {"parts": [r.label for r in shapes], "liquid": liquid}

    def draw(self, p, a):
        u = self.strength * self.unit
        tilt = 0.031 * sin(a + 0.43) + 0.011 * cos(2 * a - 0.25)
        dx = self.pose * (self.gain * 6.8 * sin(a) - (self.h / self.unit) * tilt * self.v)
        dy = self.pose * (
            self.gain * 7.1 * cos(a - 0.4)
            + (self.w / self.unit) * tilt * self.u
            + 2.1 * np.cos(2 * a + self.turn)
        )
        drift = self.falloff * (1 - self.pose)
        q = self.crest - 2 * a
        wave = np.sin(q + 0.43 * np.cos(self.turn + 3 * a)) + 0.47 * np.sin(2 * self.crest - 3 * a)
        dx += self.strands * (4.65 * np.cos(2 * a + self.turn) + 1.72 * wave)
        dy += self.strands * 3.7 * np.sin(3 * a + 0.36 * self.crest)
        if self.wet:
            dx += drift * (1.66 * wave + 0.8 * np.sin(self.turn + a))
            dy += drift * 0.86 * np.cos(q)
        rgb = advect(self.image, self.x, self.y, dx * u, dy * u, self.strength).astype(np.float32)
        brightness = (1 - 0.8 * self.pose) * (0.22 + 0.78 * self.shine) * self.strength
        rgb *= 1 + (0.092 * wave * brightness)[..., None]
        if self.wet:
            rgb += (255 - rgb) * (0.098 * brightness * smooth(wave, 0.58, 1.42))[..., None]
        return rgb


def silhouettes(s, regions, strength):
    people = find(regions, "person human man boy girl woman silhouette dancer people figure swimmer")
    shadows = find(regions, "shadow")
    # Rain, a window or a distant shoreline does not suspend a person.
    # Require evidence for immersion or an explicit airborne pose.
    wet = bool(
        find(people, "swimmer")
        or s.score("submerged", "water") > 0.40
        or (s.peak("water") > 0.56 and s.peak("sand") < 0.20 and s.peak("building") < 0.30)
    )
    airborne = s.intent == "life" and find(regions, "hair braid scarf") and not find(regions, "floor ground")
    floating = wet or airborne or any(p.action == "float" for p in people)
    if floating and people and (s.peak("figure") > 0.29 or s.score("figure") > 0.49):
        subjects = people + find(regions, "hair braid scarf skirt")
    elif shadows and any(r.mask.mean() > 0.77 for r in find(regions, "glass surface")):
        subjects = shadows + find(regions, "handle body hand leg foot")
    else:
        return None
    shapes = [r for r in subjects if r.quality > 0.65 and 0.002 < r.mask.mean() < 0.43]
    if not shapes:
        return None
    cover = union(shapes)
    x, y, w, h = cv2.boundingRect(cover)
    if (
        not 0.015 < cover.mean() < 0.40
        or min(x, y, s.grid[0] - x - w, s.grid[1] - y - h) < 16 * s.unit
        or s.guard[cover > 0].mean() > 0.1
    ):
        return None
    return SilhouetteScene(s, strength, shapes, wet)


class StreamerScene(Scene):
    """Small pennants sway from the base, even inside an inset illustration."""

    def __init__(self, s, strength, parts):
        u = s.unit
        support = union(parts)
        opening = cv2.dilate(support, kernel(9 * u))
        super().__init__(s.image, strength, "streamer", s.guard * (1 - opening))
        self.matte = support
        self.sway = np.zeros_like(self.x)
        self.fold = np.zeros_like(self.x)
        for r in parts:
            x, y, w, h = cv2.boundingRect(r.mask)
            gap = cv2.distanceTransform(1 - r.mask, cv2.DIST_L2, 5)
            reach = 1 - smooth(gap, u, min(18 * u, 0.38 * max(w, h)))
            self.control = np.maximum(self.control, reach)
            lever = smooth((y + h - self.y) / h, 0, 1)
            self.sway += min(5.7 * u, 0.115 * h) * reach * lever
            self.fold += reach * (1.7 * (self.y - y) / h + 2 * (self.x - x) / w)
        self.halo = blur(self.control, max(1, 10 * u))
        self.info = {"parts": [p.label for p in parts]}

    def draw(self, p, a):
        w = self.sway * self.strength
        dx = w * (0.82 * np.sin(2 * a - 0.42 * self.fold) + 0.25 * np.cos(3 * a - self.fold))
        dy = w * (0.31 * np.cos(a - self.fold))
        rgb = advect(self.image, self.x, self.y, dx, dy, self.strength).astype(np.float32)
        brightness = 0.11 * np.cos(2 * a - self.fold) * self.control + 0.07 * self.halo * sin(a)
        return rgb * (1 + self.strength * brightness)[..., None]
