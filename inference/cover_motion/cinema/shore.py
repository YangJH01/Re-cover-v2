"""Mask perspective waves by the waterline and the nearest land or structure."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur
from ..studio.core import Scene, kernel, patch, remap, smooth
from ..studio.water import TideScene
from .objects import union
from .select import LIQUID, find, rigid, words
from .weather import envelopes


class PaintedTide(Scene):
    """A floating subject and a drawn wave front share a slow vertical cycle."""

    def __init__(self, s, strength, actor, surface, bottom):
        super().__init__(s.image, strength, "painted-tide", s.guard)
        u = self.unit
        x0, y0, w, h = cv2.boundingRect(actor)
        self.cx = x0 + 0.50 * w
        self.cy = y0 + 0.72 * h
        self.arm = self.x - self.cx
        self.height = self.y - self.cy
        d = self.y - surface[None, :]
        # Keep the printed frame and the writing outside the scene still.
        edges = np.diff(s.image[:, ::3].astype(np.float32), axis=0)
        header = np.flatnonzero(abs(np.median(edges[: max(1, self.h // 4)], axis=1)).max(1) > 25)
        top = int(header[-1]) + 1 if header.size else 0
        end = smooth(bottom - self.y, 6 * u, 40 * u) * smooth(self.y - top, 6 * u, 42 * u)
        guard = cv2.distanceTransform(np.uint8(self.guard < 0.1), cv2.DIST_L2, 5)
        free = smooth(guard, 1.5 * u, 36 * u) * end
        padding = cv2.distanceTransform(1 - actor, cv2.DIST_L2, 5)
        self.body = free * (1 - smooth(padding, 8 * u, 69 * u)) * (1 - smooth(d, -26 * u, 36 * u))
        self.crest = free * np.exp(-np.square(d / (44 * u)))
        self.water = free * smooth(d, -2 * u, 23 * u)
        self.track = tau * (self.x / self.w * 2.55 + 0.055 * np.sin(d / (38 * u)))
        self.ripple = tau * (d / (66 * u) + self.x / self.w * 0.61)
        self.control = np.maximum.reduce([self.body, self.crest, self.water * 0.62])
        self.matte = actor
        self.extra = {"rider": self.body, "wavefront": self.crest, "water": self.water}
        self.info = {
            "waterline": round(float(np.median(surface)), 2),
            "anchor": [round(self.cx, 2), round(self.cy, 2)],
        }

    def draw(self, p, a):
        u = self.unit
        phase = self.track - 2 * a
        slow = sin(a - 0.48)
        # Lift and pitch the animal as one pose. Taper tangential motion
        # to the paper near the sides; both wave clocks close at one loop.
        theta = 0.034 * sin(a - 1.13) + 0.013 * cos(2 * a + 0.37)
        roll = 8.25 * slow + 1.65 * sin(2 * a - 0.24)
        lift = u * roll + self.arm * theta
        side = 3.75 * u * cos(a) - self.height * theta
        ripple = self.ripple + 3 * a + 0.38 * np.cos(phase)
        dy = self.crest * (0.51 * lift + u * (5.90 * np.sin(phase) + 1.50 * np.cos(2 * phase - a)))
        dy += self.water * u * 1.8 * np.cos(ripple)
        dx = self.crest * u * 3.6 * np.cos(phase) + self.water * u * 1.55 * np.sin(ripple)
        dx += self.body * (side - dx)
        dx *= smooth(np.minimum(self.x, self.w - 1 - self.x), 0, 24 * u)
        dy += self.body * (lift - dy)
        rgb = remap(self.image, self.x - dx * self.strength, self.y - dy * self.strength).astype(np.float32)
        gleam = self.water * (0.06 * np.cos(ripple + 0.4) + 0.10 * np.maximum(0, np.sin(phase + 0.25)) ** 6)
        rgb += (255 - rgb) * (gleam * self.strength)[..., None]
        return rgb


def painted_tide(s, parts, strength):
    """Look for a wide, scalloped colour boundary touching a floating subject."""
    subjects = [r for r in find(parts, "animal whale boat ship") if 0.015 < r.mask.mean() < 0.54]
    if not subjects or (s.peak("water") < 0.14 and s.score("water", "lake") < 0.24):
        return None
    h, w = s.image.shape[:2]
    r, g, b = cv2.split(s.image.astype(np.float32))
    water = np.minimum(b - r, 1.6 * (g - r))
    rows = np.median(water[:, ::3], axis=1)
    dy = max(3, round(15 * s.unit))
    jump = rows[2 * dy :] - rows[: -2 * dy]
    if not jump.size:
        return None
    for part in subjects:
        _, top, span, height = cv2.boundingRect(part.mask)
        foot = top + height
        near = np.arange(len(jump)) + dy
        valid = (abs(near - foot) < 0.11 * h) & (near > 0.35 * h) & (near < 0.89 * h)
        if not valid.any():
            continue
        i = int(np.where(valid, jump, -np.inf).argmax())
        if jump[i] < 28 or rows[i + 2 * dy] < 58:
            continue
        threshold = (rows[i] + rows[i + 2 * dy]) * 0.5
        lo = max(0, i - dy)
        hi = min(h, i + 4 * dy)
        wet = water[lo:hi] > threshold
        if wet.any(0).mean() < 0.91:
            continue
        height_map = lo + np.argmax(wet, axis=0)
        median = float(np.median(height_map))
        height_map = np.clip(height_map, median - 1.5 * dy, median + 1.5 * dy).astype(np.float32)
        surface = cv2.GaussianBlur(height_map[None], (0, 1), max(1.0, 4 * s.unit))[0]
        q1, q2 = np.percentile(surface, [8, 92])
        if q2 - q1 < 6 * s.unit or span < 0.18 * w:
            continue
        last = i + 2 * dy
        dry = np.flatnonzero(rows[last:] < threshold)
        bottom = last + int(dry[0]) if dry.size else h
        if bottom - median < 0.09 * h:
            continue
        return PaintedTide(s, strength, part.mask, surface, bottom)
    return None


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
        student = getattr(s, "student", False)
        if student and not sky_lights:
            # Require both an isolated highlight and sky at the same
            # position before treating the student's light as a sun or moon.
            for light in find(regions, "light lamp"):
                if not 0.0003 < light.mask.mean() < 0.035:
                    continue
                ix = light.mask > 0
                _, _, w, h = cv2.boundingRect(light.mask)
                if (
                    0.5 < w / h < 2.0
                    and s.field("sky")[ix].mean() > 0.45
                    and s.field("sun")[ix].mean() > 0.50
                    and np.percentile(self.image[ix], 95) > 214
                ):
                    sky_lights.append(light)
            # A lake proposal can include a road or a river bank. When a
            # light is available, make wave strength depend on corroboration.
            if sky_lights and swash.any():
                power = smooth(float(material[swash > 0].mean()), 0.36, 0.61)
                self.water *= power
                self.amp *= power
                self.turbidity *= power
                self.control = np.maximum.reduce([self.water, self.cloud * 0.56, self.breeze * 0.44])
        if sky_lights:
            light = union(sky_lights).astype(np.float32)
            halo = blur(light, max(1.5, 24 * u))
            halo /= max(0.002, float(halo.max()))
            # A patch mask is larger than the luminous core. Let the
            # remaining headroom of each pixel limit its own brightening.
            core = smooth(gray, 185, 249) if student else light
            self.halo = halo * (1 - core) * (1 - self.water)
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
    return scene if scene.water.mean() > 0.006 or scene.halo is not None else None
