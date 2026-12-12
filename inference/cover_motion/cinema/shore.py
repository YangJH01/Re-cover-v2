"""Mask perspective waves by the waterline and the nearest land or structure."""

import cv2
import numpy as np

from ..planner import blur
from ..studio.core import kernel, patch, smooth
from ..studio.water import TideScene
from .objects import union
from .select import LIQUID, find, rigid, words
from .weather import envelopes


def crest_angle(image, water):
    """Estimate the tangent of repeated ripples, modulo 180 degrees."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    power = gx * gx + gy * gy
    inside = (water > 0.65) & (power > 215)
    if inside.mean() < 0.025:
        return 0.0
    # Each sample votes in double-angle space. Sublinear weights keep one
    # sharp horizon from dominating all the small crests inside the mask.
    weight = power[inside] ** (-0.75)
    x, y = gx[inside], gy[inside]
    c = ((y * y - x * x) * weight).sum()
    s = -(2 * x * y * weight).sum()
    concentration = np.hypot(c, s) / np.sum(weight * power[inside])
    angle = float(np.arctan2(s, c) / 2)
    if concentration < 0.29 or not 0.14 < abs(angle) < 1.12:
        return 0.0
    return angle


class ShoreScene(TideScene):
    def __init__(self, s, strength, regions, liquid):
        super().__init__(s, strength)
        self.name = "shore"
        u = self.unit
        hard, free = envelopes(s, regions)
        material = s.field("water")
        other = [
            r
            for r in regions
            if not rigid(r)
            and (
                r.action == "protect"
                or not words(r).isdisjoint(
                    {
                        "bridge",
                        "wall",
                        "pier",
                        "path",
                        "boat",
                        "car",
                        "ship",
                        "stone",
                        "rock",
                        "fish",
                        "dragon",
                        "island",
                        "bird",
                        "tree",
                        "shore",
                        "shoreline",
                        "dog",
                        "cat",
                        "coast",
                        "animal",
                        "hand",
                        "body",
                        "pole",
                    }
                )
            )
        ]
        other = [r for r in other if 0.0005 < r.mask.mean() < 0.7]
        if other:
            # A large box can merge a foreground subject with its wake, or
            # classify its reflection as a solid. Keep the conflicting detail
            # mobile only where a second, local water estimate is strong.
            guard = np.zeros_like(regions[0].mask)
            for r in other:
                anchor = r.mask
                if anchor.mean() > 0.08:
                    anchor = anchor * (material < 0.47)
                guard = np.maximum(guard, anchor)
            hard = np.maximum(hard, guard)
            free *= smooth(cv2.distanceTransform(1 - guard, cv2.DIST_L2, 5), u, 14 * u)
        self.guard = np.maximum(self.guard, hard)
        swash = union(liquid) if liquid else np.uint8(self.water > 0.41)
        confident = (material > 0.52).astype(np.uint8)
        connected = cv2.dilate(swash, kernel(19 * u))
        swash = np.maximum(swash, connected * confident)
        # Let small specular holes move with the water around them.
        swash = cv2.morphologyEx(swash, cv2.MORPH_CLOSE, kernel(max(2, 5.8 * u)))
        inner = cv2.distanceTransform(swash, cv2.DIST_L2, 5)
        wet = smooth(inner, 1.45 * u, 11 * u)
        wet = np.maximum(wet, 0.86 * smooth(material, 0.39, 0.73) * self.water)
        # Sharp waterline from segmentation, not an upscaled patch transition.
        self.water = wet * (0.81 + 0.19 * self.water) * free
        self.angle = crest_angle(self.image, self.water)
        if self.angle:
            self.wavefronts(0, self.water)
            self.info["water_angle_deg"] = round(float(np.degrees(self.angle)), 2)
        self.amp = self.water * (0.84 + 0.41 * s.motion) * u * strength * (0.57 + self.depth)
        self.breeze *= free
        self.cloud *= free
        self.illumination *= free
        self.raft = None
        self.extra.update(water=self.water, anchored=self.guard)
        self.control = np.maximum.reduce([self.water, self.cloud * 0.56, self.breeze * 0.44])
        self.matte = swash
        self.reflection = 0.4 + 0.75 * s.color
        self.turbidity = (0.66 + 0.65 * s.persistence) * self.water
        # On smooth painted water, a photographic glint can look like white tape.
        gray = cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        contrast = blur(abs(gray - blur(gray, max(1, 2.6 * u))), max(1, 9 * u))
        relief = 0.12 + 0.88 * smooth(contrast, 2, 9)
        self.reflection *= relief
        self.turbidity *= relief
        self.halo = None
        sky_lights = [
            r
            for r in find(regions, "sun moon star")
            if 0.00012 < r.mask.mean() < 0.063 and r.action != "protect"
        ]
        if sky_lights:
            light = union(sky_lights).astype(np.float32)
            halo = blur(light, max(1.5, 24 * u))
            halo /= max(0.002, float(halo.max()))
            self.halo = halo * (1 - light) * (1 - self.water)
            self.control = np.maximum(self.control, self.halo)
        self.ray = blur(self.image.max(2).astype(np.float32) / 255, max(1, 9 * u))
        self.info["parts"] = [r.label for r in liquid]

    def draw(self, p, angle):
        rgb = super().draw(p, angle)
        phase = (
            0.5 * np.sin(self.a - 3 * angle)
            + 0.3 * np.sin(self.b - 2 * angle)
            + 0.2 * np.sin(self.c - 5 * angle)
        )
        ridges = patch((self.w, self.h), smooth(phase, 0.47, 0.87))
        shimmer = ridges * (0.1 + 0.32 * self.ray)
        rgb += (255 - rgb) * ((shimmer - 0.019) * self.turbidity * self.strength)[..., None]
        if self.halo is not None:
            pulse = self.strength * (0.21 + 0.19 * np.cos(angle - 0.55) + 0.056 * np.sin(2 * angle))
            rgb += (255 - rgb) * (pulse * self.halo)[..., None] * np.float32([1, 0.78, 0.58])
        return rgb


def shore(s, parts, strength):
    liquid = [
        r
        for r in parts
        if not words(r).isdisjoint(LIQUID)
        and r.mask.mean() > 0.012
        and r.mask.mean() < 0.87
        and r.quality > 0.66
        and not ("pattern" in words(r))
    ]
    boundary = find(parts, "dock pier pontoon harbor bridge shore jetty")
    if not liquid and not (boundary and s.peak("water") > 0.52):
        return None
    if s.peak("water") < 0.23:
        return None
    if find(parts, "boat oar") and s.peak("figure") > 0.21:
        return None
    scene = ShoreScene(s, strength, parts, liquid)
    return scene if scene.water.mean() > 0.006 else None
