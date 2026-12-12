"""Guide movement of painted pigment without moving the paper behind it."""

from math import sin, tau

import cv2
import numpy as np

from inference.motion_field import FlowField

from ..planner import blur
from ..studio.core import Scene, patch, remap, smooth
from .objects import union
from .select import find
from .weather import noise


class PigmentScene(Scene):
    def __init__(self, s, strength, parts, kind):
        super().__init__(s.image, strength, kind, s.guard)
        u = self.unit
        rgb = self.image.astype(np.float32)
        self.source = rgb
        self.field = noise((self.w // 2, self.h // 2), 15, (6, 8), 4)
        self.twist = noise((self.w // 2, self.h // 2), 826, (8, 5), 4)
        centers = find(parts, "bloom core center vortex centre")
        center = [r for r in centers if 0.001 < r.mask.mean() < 0.23]
        if center:
            y, x = np.nonzero(center[0].mask)
            self.cx, self.cy = float(np.mean(x)), float(np.mean(y))
        else:
            self.cx, self.cy = self.w / 2, self.h / 2
        self.dx = self.x - self.cx
        self.dy = self.y - self.cy
        self.size = (self.w, self.h)
        radius = np.hypot(self.dx, self.dy)
        self.radial = radius / max(2, min(self.h, self.w))
        self.phase = self.radial * tau * 2.83
        protect = cv2.distanceTransform(np.uint8(self.guard < 0.23), cv2.DIST_L2, 5)
        rim = np.minimum.reduce((self.x, self.y, self.w - 1 - self.x, self.h - 1 - self.y))
        inside = smooth(rim, 2 * u, 49 * u) * smooth(protect, 2 * u, 24 * u)
        self.control = inside
        self.rise = None
        if kind == "color-bloom":
            saturation = rgb.max(2) - rgb.min(2)
            mask = smooth(blur(saturation, max(1, 9 * u)), 6, 44)
            self.control *= mask * (1 - smooth(self.radial, 0.34, 0.57))
        if kind == "rolling-plume":
            clouds = [
                r
                for r in find(parts, "cloud mist smoke plume fire flame vapor feather dust splash")
                if r.mask.mean() < 0.9
            ]
            envelope = union(clouds).astype(np.float32) if clouds else s.motion
            self.control *= np.maximum(blur(envelope, max(1, 14 * u)), 0.035 * s.motion)
            # Estimate a preferred wind axis from the footprint of the paint.
            y, x = np.nonzero(envelope > 0.41)
            horizontal = len(x) > 0 and np.ptp(x) > 1.26 * max(1, np.ptp(y))
            self.rate = 2
            amount = self.control * strength * u * (18 + 36 * s.persistence)
            self.rise = FlowField(
                amount * (1 if horizontal else 0.14),
                amount * (-0.29 if horizontal else -1),
            )
            self.base = blur(rgb, max(1, 3 * u))
            self.detail = rgb - self.base
        self.curl = patch(self.size, self.field)
        self.cross = patch(self.size, self.twist)
        self.power = self.control * self.strength * (0.64 + 0.60 * s.motion)
        self.extra["paint"] = self.control

    def draw(self, p, a):
        shift = self.power * self.unit
        ripple = np.sin(2 * a + self.phase + 0.76 * self.curl)
        lift = np.sin(a - 0.42 * self.phase + 0.54 * self.cross)
        if self.rise is not None:
            dx = shift * (2.7 * ripple + 3.3 * lift)
            dy = shift * (1.85 * lift + 1.1 * np.cos(3 * a + self.cross))
            plate = self.rise.render(self.base, self.rate * p)
            # Preserve fine strands with a single cubic sample and use the
            # overlapping transport only for low spatial frequencies.
            detail = cv2.remap(
                self.detail,
                self.x - dx,
                self.y - dy,
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            warped = cv2.remap(
                self.base,
                self.x - dx,
                self.y - dy,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            rgb = 0.69 * plate + 0.31 * warped + detail * (1 + 0.06 * self.control)[..., None]
            return rgb * (1 + 0.045 * self.power * (ripple + 0.36 * lift))[..., None]
        # In the radial case angular momentum falls off outside the pigment.
        rotation = self.power * (0.09 * sin(a) + 0.047 * ripple)
        zoom = self.power * (0.073 * np.cos(2 * a - self.phase) + 0.023 * lift)
        c, d = np.cos(rotation), np.sin(rotation)
        sx = self.cx + (self.dx * c + self.dy * d) * (1 - zoom) + shift * 2.35 * lift
        sy = self.cy + (self.dy * c - self.dx * d) * (1 - zoom) - shift * 1.95 * ripple
        rgb = remap(self.source, sx, sy)
        caustic = np.maximum(0, np.cos(self.phase - 2 * a)) ** 4
        rgb += (255 - rgb) * ((0.32 * caustic - 0.08) * self.power)[..., None]
        return rgb


def striped(s):
    """Require long repeated edges before lighting an entire sheet as line art."""
    if s.intent != "flow" or s.score("line") <= 0.52:
        return False
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (320, 320), interpolation=cv2.INTER_AREA)
    dx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    dy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    for x, y, axis in ((dx, dy, 0), (dy, dx, 1)):
        length = ((x > 40) & (x > 1.85 * y)).mean(axis)
        peaks = (length > 0.32) & (length >= np.roll(length, 1)) & (length > np.roll(length, -1))
        if peaks.sum() >= 8 and length[peaks].mean() > 0.50:
            return True
    return False


class GrainScene(Scene):
    """Transport pigment along the local tangent while retaining the paper grain."""

    def __init__(self, s, strength, parts):
        super().__init__(s.image, strength, "grain-flow", s.guard)
        u = self.unit
        small = (max(64, round(self.w / 2)), max(64, round(self.h / 2)))
        size = (self.w, self.h)
        src = cv2.resize(s.image, small, interpolation=cv2.INTER_AREA).astype(np.float32)
        light = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        # Signed edges cancel on neighbouring strokes. A tensor preserves
        # their common unoriented axis. Transport is tangential to the edges.
        tx = cv2.Sobel(light, cv2.CV_32F, 1, 0)
        ty = cv2.Sobel(light, cv2.CV_32F, 0, 1)
        radius = max(1.5, 6 * u)
        a = blur(ty * ty - tx * tx, radius)
        b = blur(-2 * tx * ty, radius)
        total = blur(tx * tx + ty * ty, radius)
        energy = np.hypot(a, b)
        correct = np.clip(energy / (total + 10), 0, 1)
        a /= np.maximum(1, energy)
        b /= np.maximum(1, energy)
        theta = 0.5 * np.arctan2((b * correct).sum(), (a * correct).sum())
        # Pick one sign consistently across the page. A still has no absolute direction.
        if abs(np.sin(theta)) > 0.7 and theta < 0:
            theta += np.pi
        vx, vy = float(np.cos(theta)), float(np.sin(theta))
        self.info["grain_angle"] = round(float(np.degrees(theta)), 1)
        dx = 0.5 * ((1 + a) * vx + b * vy)
        dy = 0.5 * (b * vx + (1 - a) * vy)
        self.tx = patch(size, dx)
        self.ty = patch(size, dy)
        weight = patch(size, correct)
        d = cv2.distanceTransform(np.uint8(s.guard < 0.2), cv2.DIST_L2, 5)
        rim = np.minimum.reduce([self.x, self.w - 1 - self.x, self.y, self.h - 1 - self.y])
        zone = smooth(d, 2 * u, 23 * u) * smooth(rim, 0, 27 * u)
        threads = [
            r for r in find(parts, "vein thread channel crack streak river") if 0.002 < r.mask.mean() < 0.33
        ]
        focus = blur(union(threads).astype(np.float32), max(1.0, 4 * u)) if threads else np.ones_like(weight)
        # Leave a blank paper margin and the corners of an inset painting still.
        rgb = s.image.astype(np.float32)
        tone = np.median(rgb[::6, ::6], axis=(0, 1))
        different = np.max(abs(rgb - tone), 2)
        if (different < 10).mean() > 0.35:
            pigment = (different > 39).astype(np.uint8)
            inside = cv2.distanceTransform(pigment, cv2.DIST_L2, 5)
            zone *= smooth(inside, 2 * u, 15 * u)
        self.lines = bool(threads) or striped(s)
        self.control = zone * (0.18 + 0.82 * focus) * (0.49 + 0.51 * weight) * (0.52 + 0.48 * s.motion)
        self.channel = focus * zone
        self.contrast = smooth(patch(size, np.sqrt(total)), 12, 86)
        self.rough = patch(size, noise(small, 291, (10, 12), 3))
        self.speed = self.control * strength * u
        travel = self.speed * (12 + 44 * s.persistence)
        self.flow = FlowField(travel * self.tx, travel * self.ty)
        self.phase = tau * (self.x * vx + self.y * vy) / (230 * u) + 0.85 * patch(
            size, noise(small, 55, (5, 5), 3)
        )
        self.base = blur(s.image.astype(np.float32), max(0.76, 1.15 * u))
        self.detail = s.image - self.base
        self.extra["grain"] = weight
        self.extra["wind"] = self.control

    def draw(self, p, a):
        source = self.flow.render(self.base, p * 2)
        wave = self.phase - 3 * a
        ripple = self.speed * (3.8 * np.sin(wave) + 1.07 * np.sin(1.72 * self.phase - 4 * a + 0.5))
        detail = remap(self.detail, self.x - ripple * self.tx, self.y - ripple * self.ty)
        if self.lines:
            glint = (0.5 + 0.5 * np.cos(wave + 0.33 * self.rough)) ** 6
        else:
            glint = (0.5 + 0.5 * np.cos(wave + 1.33 * self.rough)) ** 9
        rgb = source + detail
        gain = self.strength * self.control
        if self.lines:
            dye = self.strength * self.channel * (0.6 + 0.4 * self.contrast)
            rgb += (255 - rgb) * ((0.44 * glint - 0.067) * dye)[..., None]
            return rgb * (1 + (0.14 * dye * np.sin(wave))[..., None])
        local = gain * (0.23 + 0.77 * self.contrast)
        rgb += (255 - rgb) * ((0.115 * glint - 0.018) * local)[..., None]
        return rgb * (1 + (0.058 * local * np.sin(wave + self.rough))[..., None])


def grain(s, parts, strength):
    if s.score("abstract") < 0.35 or s.score("fluid", "waves") < 0.34:
        return None
    if s.peak("figure") > 0.46 or s.peak("apparel") > 0.49 or s.guard.mean() > 0.24:
        return None
    if find(parts, "vein crack wave ripple streak ink stroke current stream river"):
        return GrainScene(s, strength, parts)
    return None
