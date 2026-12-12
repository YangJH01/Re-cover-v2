"""Coupled motion for a standing figure, flowing hair and nearby cloth."""

from math import tau

import cv2
import numpy as np

from ..planner import blur, peak
from .core import Scene, advect, biggest, kernel, patch, smooth


def overlay_letters(image, types, detected):
    """Trace a recurring printed color from detected text into matching flourishes."""
    u = min(image.shape[:2]) / 640
    h, s, v = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    sample = (detected > 0) & (v > 130) & (s > 130)
    out = np.zeros_like(detected, np.uint8)
    if np.count_nonzero(sample) < max(15, 90 * u * u):
        return out
    bins = np.bincount(h[sample], minlength=180)
    mode = int(bins.argmax())
    gap = np.abs((h.astype(np.int16) - mode + 90) % 180 - 90)
    if (gap[sample] < 5).mean() < 0.44:
        return out
    color = ((gap < 6) & (v > 145) & (s > 138)).astype(np.uint8)
    link = cv2.dilate(color, kernel(max(1, u * 2)))
    groups, labels, stats, centers = cv2.connectedComponentsWithStats(link)
    mass = np.bincount(labels.ravel(), weights=((types > 0.15) * color).ravel(), minlength=groups)
    keep = (mass > max(6, 24 * u * u)) & (stats[:, 2:4].max(axis=1) > 12 * u)
    keep[0] = False
    mask = (keep[labels] * color).astype(np.uint8)
    if mask.mean() > 0.16:
        return out
    # A detached accent can lie entirely between the letter strokes. A
    # lower-resolution type map need not cover the inside of every glyph.
    if keep.sum() >= 3 and mask.mean() > 0.012:
        hull = cv2.convexHull(cv2.findNonZero(mask))
        extra = (~keep) & (stats[:, 4] > 260 * u * u)
        extra[0] = False
        for i in np.flatnonzero(extra):
            if cv2.pointPolygonTest(hull, tuple(centers[i]), False) >= 0:
                keep[i] = True
        expanded = keep[labels] * color
        if expanded.mean() <= 0.16:
            mask = expanded.astype(np.uint8)
    return cv2.dilate(mask, kernel(max(1, u * 2)))


def support(a, level, reach, fade):
    region = (a >= level).astype(np.float32)
    return blur(cv2.dilate(region, kernel(max(1, reach))), max(1, fade))


def extent(mask):
    y, x = np.nonzero(mask)
    if not len(y):
        raise ValueError("Cannot locate a region in an empty map")
    return tuple(float(v) for v in (x.min(), x.max(), y.min(), y.max()))


class HairScene(Scene):
    """One continuous backward map. Never composite a moving lock over its old silhouette."""

    def __init__(self, image, strength, m, detected, proximity=None):
        h, w = image.shape[:2]
        unit = min(h, w) / 640

        def full(name):
            return patch((w, h), m[name])

        text = full("type")
        letters = overlay_letters(image, text, detected)
        guard = np.maximum(detected, letters)
        guard = np.maximum(guard, blur(guard, max(0.5, unit)))
        super().__init__(image, strength, "wind-hair", guard)
        self.source = image
        # Back off gradually where a printed stroke crosses a moving hem.
        distance = cv2.distanceTransform((guard < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        self.clearance = smooth(distance, 0, unit * (13 + 19 * strength))
        hair = full("hair")
        figure = full("figure")
        attire = full("apparel")
        cloth = full("fabric")
        face = full("face")
        keep = biggest(hair > max(0.19, 0.49 * peak(hair)))
        x0, x1, y0, y1 = extent(keep)
        span = max(8, x1 - x0)
        depth = max(8, y1 - y0)
        # The upper central part supports the hair. Free ends can extend past the coarse score.
        upper = (keep > 0) & (self.y < y0 + depth * 0.27)
        xx = self.x[upper]
        weights = (hair[upper] + 0.8 * face[upper] + figure[upper]) ** 2
        self.hx = float(np.average(xx, weights=weights))
        self.hy = y0 + 0.14 * depth
        self.info = {
            "root": [round(self.hx, 2), round(self.hy, 2)],
            "hair_size": [span, depth],
            "overlay_fraction": round(float(letters.mean()), 5),
        }
        x = (self.x - self.hx) / (0.52 * span)
        y = (self.y - self.hy) / depth
        lateral = np.abs(x)
        radial = np.sqrt((0.89 * x) ** 2 + (1.05 * y) ** 2)
        length = smooth(radial, 0.12, 1.19)
        hair_support = support(keep, 0.5, 0.114 * depth, 0.091 * depth)
        # Release the fringe but preserve the rigid part of a face.
        hair_support *= 1 - 0.95 * smooth(face, 0.31, 0.63)
        hair_support *= 1 - smooth(y, 0.75, 1.12) * smooth(attire, 0.08, 0.55)
        self.strands = hair_support * length
        self.lag = radial * 2.75 - 0.25 * x
        self.split = np.tanh(x * 2.2)
        self.layers = tau * (0.86 * x + 0.25 * y + 0.28 * radial)
        threshold = max(0.19, 0.52 * peak(figure))
        fy = self.y[figure >= threshold]
        foot = float(np.percentile(fy, 99)) if fy.size else h
        self.pose = support(np.maximum(figure, hair), threshold, 12 * unit, 12 * unit)
        self.pose *= 1 - smooth(self.y, self.hy, max(foot, self.hy + 1))
        self.pose = np.maximum(self.pose, 0.9 * hair_support)
        self.pose *= 1 - 0.82 * smooth(face, 0.45, 0.78)
        self.skirt = np.zeros_like(hair)
        if peak(attire) > 0.35:
            surface = np.sqrt(attire * cloth)
            cloth_support = support(surface, 0.49 * peak(surface), 8 * unit, 9 * unit)
            drop = smooth(self.y, y1 - 0.09 * depth, y1 + 0.65 * depth)
            self.skirt = cloth_support * drop * (0.42 + 0.58 * smooth(lateral, 0.18, 0.85))
            self.skirt *= 1 - smooth(self.y, y1 + 0.78 * depth, y1 + depth)
        self.fold = tau * (0.78 * x - 0.42 * y)
        self.control = np.maximum.reduce((self.strands, 0.22 * self.pose, 0.52 * self.skirt)) * (1 - guard)
        self.matte = keep
        self.extra = {"garment": self.skirt, "overlay": letters, "hair_falloff": self.strands}
        value = self.source.max(axis=2).astype(np.float32) / 255
        self.radiance = blur(smooth(value, 0.64, 0.99) * (1 - smooth(figure, 0.2, 0.55)), max(1, unit * 5))
        self.light_phase = tau * (self.x / w * 1.36 + 0.71 * self.y / h)
        stage = self.source.astype(np.float32)
        bright = stage * smooth(value, 0.77, 0.99)[..., None]
        self.bloom = blur(bright, max(1.5, 10 * unit)) * (1 - self.pose[..., None])
        self.blink = blur(bright, max(0.75, unit * 2)) * (1 - self.pose[..., None])
        self.unit = unit
        self.backlight = None
        self.separate_lights(proximity)

    def separate_lights(self, depth):
        """Pin distant lamps and move the foreground residual over their reconstructed light."""
        if depth is None:
            return
        u = self.unit
        lamp = (self.source.min(2) > 214) & (depth < 0.23) & (self.guard < 0.01)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(lamp.astype(np.uint8))
        _, _, w, h, area = stats.T
        anchors = (
            (area > max(3, 10 * u * u)) & (w < 0.11 * self.w) & (h < 0.11 * self.h) & (area > 0.27 * w * h)
        )
        anchors[0] = False
        lights = anchors[labels]
        distance = cv2.distanceTransform((~lights).astype(np.uint8), cv2.DIST_L2, 5)
        if not np.any((distance < 30 * u) & (self.strands > 0.16)):
            return
        # The bright patch is behind the subject. Ignore literal white ink on the hair.
        peaks = depth[self.matte > 0]
        if not len(peaks) or np.percentile(peaks, 75) < 0.46:
            return
        cover = smooth(depth, 0.04, 0.29)
        reach = 1 - smooth(distance, 12 * u, 52 * u)
        band = (depth > 0.105) & (distance < 48 * u)
        reference = cv2.inpaint(self.source, band.astype(np.uint8), max(2, round(5.5 * u)), cv2.INPAINT_NS)
        plane = blur(reference.astype(np.float32), max(0.70, 1.53 * u))
        self.backlight = plane * reach[..., None]
        visible = 1 - cover
        self.source = np.dstack((self.source - self.backlight * visible[..., None], visible))
        self.extra["fixed_lamps"] = reach * visible
        self.info["lamps"] = int(anchors.sum())

    def draw(self, p, angle):
        a = angle
        # Spring response along each lock. The two sides bend in a common wind
        # but lift differently. Keep motion continuous across thin rim highlights.
        q = 2 * a - self.lag
        dx = self.pose * (2.55 * np.sin(a - 0.6) + 0.91 * np.sin(2 * a + 0.19))
        dy = self.pose * (-1.7 * np.sin(2 * a - 0.94) + 0.52 * np.cos(a + 0.74))
        dx += self.strands * (
            10.1 * np.sin(q) + 3.6 * np.sin(3 * a + self.layers - 0.6) + 2.7 * np.sin(a - self.lag - 0.4)
        )
        dy += self.strands * (
            self.split * (6.4 * np.sin(q + 0.28) + 2.0 * np.sin(3 * a - 0.84 * self.lag))
            + 3.75 * np.cos(2 * a - 0.8 * self.lag)
            + 1.0 * np.sin(4 * a + self.layers)
        )
        dx += self.skirt * (3.3 * np.sin(2 * a - 2.25) - 1.52 * np.cos(a + self.fold))
        dy += self.skirt * (4.15 * np.cos(2 * a - 0.8 * self.fold) + 1.9 * np.cos(3 * a + self.fold))
        dx, dy = self.steer(dx, dy, 0.14)
        movement = self.strength * self.unit
        # Taper the warp across text. The original colored ink is restored once, after resampling.
        scale = movement * self.clearance
        rgb = advect(self.source, self.x, self.y, dx * scale, dy * scale, self.strength).astype(np.float32)
        if self.backlight is not None:
            rgb = rgb[:, :, :3] + self.backlight * rgb[:, :, 3:]
        sheen = 0.057 * self.strands * np.sin(q + self.layers) + 0.055 * self.skirt * np.sin(
            self.fold - 2 * a
        )
        glow = self.radiance * (
            0.09 * np.sin(self.light_phase + 2 * a) + 0.10 * np.cos(0.65 * self.light_phase - 3 * a)
        )
        rgb *= (1 + self.strength * (sheen + glow))[..., None]
        rgb += self.bloom * (self.strength * (0.14 + 0.175 * np.sin(self.light_phase - 2 * a)))[..., None]
        rgb += self.blink * (self.strength * (0.13 * np.cos(4 * a + self.light_phase * 1.65)))[..., None]
        return rgb
