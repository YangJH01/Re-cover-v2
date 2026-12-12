"""Local wind, cloud advection and changing light with a stationary architecture layer."""

from math import cos, sin, tau

import cv2
import numpy as np

from inference.motion_field import FlowField

from ..planner import blur
from ..studio.ambient import print_strokes
from ..studio.core import Scene, kernel, patch, remap, smooth
from .objects import union
from .select import find, has, rigid


def envelopes(s, regions):
    """Treat a mask as geometric evidence only when it actually covers local detail."""
    anchors = [
        r
        for r in regions
        if (rigid(r) or has(r, "person man woman boy girl human animal car boat")) and r.mask.mean() < 0.65
    ]
    fixed = union(anchors) if anchors else np.zeros(s.guard.shape, np.uint8)
    # A foreground trunk is anchored even when a coarse foliage patch spans
    # the entire forest. Recover adjacent slender trunks from the original.
    trunks = find(regions, "trunk")
    if trunks and s.score("forest") > 0.35:
        gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
        ridges = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel(8 * s.unit))
        height = max(3, round(27 * s.unit))
        vertical = cv2.morphologyEx(
            (ridges > 12).astype(np.uint8), cv2.MORPH_OPEN, np.ones((height, 1), np.uint8)
        )
        fixed = np.maximum(fixed, np.maximum(union(trunks), vertical))
    # When a title touches an inset photograph, its connected component extends
    # beyond the frame. Estimate the four edges from sustained rows and columns.
    im = s.image
    corners = im[:: im.shape[0] - 1, :: im.shape[1] - 1].reshape(-1, 3).astype(np.float32)
    paper = np.median(corners, axis=0)
    if np.min(paper) > 195 and np.abs(corners - paper).max() < 12:
        inside = np.abs(im - paper).max(2) > 25
        x = np.flatnonzero(inside.mean(0) > 0.38)
        y = np.flatnonzero(inside.mean(1) > 0.38)
        if x.size and y.size and min(x[0], y[0], im.shape[1] - x[-1], im.shape[0] - y[-1]) > 8 * s.unit:
            window = np.zeros_like(fixed)
            window[y[0] : y[-1] + 1, x[0] : x[-1] + 1] = 1
            if window.mean() > 0.21 and inside[window > 0].mean() > 0.82:
                fixed = np.maximum(fixed, 1 - window)
    fixed = cv2.dilate(fixed, kernel(max(1, 1.8 * s.unit)))
    limit = fixed.astype(np.float32)
    limit = np.maximum(limit, smooth(s.field("building"), 0.28, 0.67))
    free = cv2.distanceTransform((np.maximum(limit, s.guard) < 0.15).astype(np.uint8), cv2.DIST_L2, 5)
    return limit, smooth(free, 2 * s.unit, 22 * s.unit)


def signal(s, name, low, high):
    return smooth(s.field(name), low, high)


def noise(size, seed, cells, levels=4):
    """A spatially periodic height field at decreasing spatial scales."""
    rng = np.random.default_rng(seed)
    y, x = np.indices(size[::-1], np.float32)
    out = 0
    for level in range(levels):
        w, h = [max(3, round(n * 2**level)) for n in cells]
        values = rng.normal(size=(h, w)).astype(np.float32)
        out += 0.51**level * cv2.remap(
            values,
            x * w / size[0],
            y * h / size[1],
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_WRAP,
        )
    return (out - out.mean()) / max(0.01, float(out.std()))


def translate(field, p):
    offset = field.shape[1] * (p % 1)
    return cv2.addWeighted(
        np.roll(field, int(offset), axis=1),
        1 - offset % 1,
        np.roll(field, int(offset) + 1, axis=1),
        offset % 1,
        0,
    )


class VeilScene(Scene):
    """Move a coloured band of light while its dark foreground stays still."""

    def __init__(self, s, strength, band, parts):
        super().__init__(s.image, strength, "sky-glow", s.guard)
        u = self.unit
        self.source = s.image.astype(np.float32)
        # Keep the trajectory in the sky even at the silhouette of a tree.
        foreground = find(parts, "tree person house building")
        if foreground:
            self.guard = np.maximum(self.guard, union(foreground))
        edge = cv2.distanceTransform(np.uint8(self.guard < 0.2), cv2.DIST_L2, 5)
        self.control = blur(band, max(1, 8 * u)) * smooth(edge, u, 24 * u)
        self.control *= 1 - smooth(self.y / self.h, 0.75, 0.94)
        self.control *= smooth(np.minimum(self.x, self.w - 1 - self.x), 0, 36 * u)
        self.power = strength * self.control
        self.travel = np.minimum(self.power * u, np.maximum(0, edge - 1) / 24)
        self.phase = tau * (self.x / self.w * 1.26 - 0.46 * self.y / self.h)
        self.curl = patch((self.w, self.h), noise((150, 150), 194, (4, 4), 4))
        self.track = tau * (self.x / self.w * 8 - 0.53 * self.y / self.h) + self.curl * 0.64

    def draw(self, p, a):
        wave = self.phase - a + 0.55 * np.sin(self.phase * 1.6 + 2 * a)
        fold = np.sin(wave) + 0.44 * np.cos(1.7 * self.phase - 2 * a + 0.42 * self.curl)
        ray = 0.5 + 0.5 * np.cos(self.track - 2 * a + 1.4 * fold)
        gain = self.travel
        x = self.x - gain * (10.0 * fold + 2.5 * self.curl)
        y = self.y - gain * (16 * np.cos(wave + 0.3) + 7.5 * (ray - 0.5))
        sample = remap(self.source, x, y)
        scale = self.power * (0.23 * fold + 0.31 * ray**3 - 0.05)
        return sample * (1 + scale[..., None])


def sky_glow(s, parts, strength):
    if (
        s.intent != "air"
        or s.peak("sky") < 0.38
        or s.score("stars", "space") < 0.42
        or not find(parts, "cloud sky")
    ):
        return None
    rgb = s.image.astype(np.float32)
    if (rgb.max(2) < 44).mean() < 0.38:
        return None
    field = smooth(np.ptp(rgb, 2), 20, 100) * smooth(rgb.max(2), 24, 132)
    if not 0.04 < field.mean() < 0.42:
        return None
    return VeilScene(s, strength, field, parts)


def print_rules(image, u):
    """Trace thin white rules even when the scene is allowed to move freely."""
    light = image.min(axis=2)
    strokes = np.zeros_like(light)
    for src, mask in ((light, strokes), (light.T, strokes.T)):
        bright = cv2.morphologyEx(src, cv2.MORPH_TOPHAT, np.ones((1, max(5, 2 * round(5 * u) + 1)), np.uint8))
        ink = np.uint8((bright > 16) & (src >= 212))
        # Suppress separate leaves, roots and speckles. An almost unbroken
        # line is stronger evidence for a printed bar than a bright patch.
        span = max(12, round(0.17 * len(src)))
        gap = max(3, 2 * round(2 * u) + 1)
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8))
        mask[:] |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((span, 1), np.uint8))
    return strokes


def structural_edges(gray, u):
    """Separate continuous straight contours from dotted patterns in a print."""
    lines = cv2.HoughLinesP(
        cv2.Canny(gray, 48, 111),
        1,
        np.pi / 360,
        threshold=max(14, round(44 * u)),
        minLineLength=max(12, round(55 * u)),
        maxLineGap=max(2, round(6 * u)),
    )
    strokes = np.zeros_like(gray)
    width = max(2, round(4 * u))
    if lines is not None:
        for x, y, a, b in lines.reshape(-1, 4):
            cv2.line(strokes, (x, y), (a, b), 1, width)
    # A dense halftone can produce hundreds of long Hough lines by
    # joining unrelated dots. Require continuous support in that case.
    if strokes.mean() > 0.22:
        strokes.fill(0)
        segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
        if segments is not None:
            for x, y, a, b in segments.reshape(-1, 4):
                if (a - x) ** 2 + (b - y) ** 2 >= max(12, 59 * u) ** 2:
                    cv2.line(
                        strokes,
                        (round(float(x)), round(float(y))),
                        (round(float(a)), round(float(b))),
                        1,
                        width,
                    )
    # Even a noisy print can have a solid rule across it. Opposite
    # gradients cancel in the median along a row or column.
    for values, mask in ((gray, strokes), (gray.T, strokes.T)):
        slope = np.diff(values.astype(np.float32), axis=0)
        rows = np.flatnonzero(abs(np.median(slope, axis=1)) > 38)
        pad = max(1, round(2 * u))
        for row in rows:
            mask[max(0, row - pad) : row + 2 + pad] = 1
    return strokes


class WeatherScene(Scene):
    """Large air masses travel past the horizon; anchored foliage bends in gusts."""

    def __init__(self, s, strength, regions, kind, *, preserve_lines=False, confidence=None):
        super().__init__(s.image, strength, kind, print_strokes(s))
        u = self.unit
        fixed, free = envelopes(s, regions)
        if confidence:
            # General foliage masks often include the trunk. Let stiff
            # foreground patches constrain both wind and distant clouds.
            support = np.minimum(confidence["hard"], confidence["fixed"])
            support *= 1 - smooth(confidence["sway"], 0.32, 0.78)
            solid = smooth(patch((self.w, self.h), support), 0.25, 0.60)
            fixed = np.maximum(fixed, solid)
            self.guard = np.maximum(self.guard, solid)
            free *= 1 - solid
        # A thin overprint can sit directly on top of sky or foliage.
        # Limit the sampling field as well as protecting the final pixels.
        rules = print_rules(s.image, u)
        if rules.any():
            ink = cv2.dilate(rules, kernel(max(1, 2 * u)))
            fixed = np.maximum(fixed, ink)
            self.guard = np.maximum(self.guard, ink)
            free *= smooth(cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5), 1.5 * u, 26 * u)
        if preserve_lines:
            strokes = structural_edges(cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY), u)
            fixed = np.maximum(fixed, strokes)
            free *= smooth(cv2.distanceTransform(1 - strokes, cv2.DIST_L2, 5), u, 27 * u)
        if s.intent == "foliage":
            for item in find(regions, "circle disc globe"):
                if 0.012 < item.mask.mean() < 0.28:
                    fixed = np.maximum(fixed, item.mask)
                    free *= smooth(cv2.distanceTransform(1 - item.mask, cv2.DIST_L2, 5), u, 16 * u)
        self.fixed = fixed
        if kind != "moving-mist":
            self.guard = np.maximum(self.guard, blur(fixed, max(1, 3 * u)))
        sky = signal(s, "sky", 0.14, 0.65)
        canopy = signal(s, "foliage", 0.12, 0.5)
        shapes = find(regions, "leaf leaves foliage branch branches tree frond grass")
        shapes = [r for r in shapes if r.mask.mean() < 0.58 and not has(r, "trunk")]
        if shapes:
            canopy = np.maximum(canopy, blur(union(shapes).astype(np.float32), max(1, 4 * u)))
        if confidence:
            # Fine leaves and grass occupy small patches. The original motion
            # response sets how much of the connected shape bends.
            hinted = np.maximum.reduce([confidence[name] for name in ("tree", "leaf", "flower")])
            level = patch((self.w, self.h), hinted)
            sway = patch((self.w, self.h), confidence["sway"])
            if kind == "canopy":
                canopy = np.maximum(canopy, smooth(level, 0.36, 0.79))
                canopy *= 0.40 + 0.60 * np.maximum(smooth(level, 0.22, 0.68), smooth(sway, 0.20, 0.60))
            else:
                canopy *= 0.21
        hard = signal(s, "mountain", 0.26, 0.61)
        clouds = find(regions, "cloud clouds mist haze fog smoke")
        air = sky * (0.34 + 0.66 * signal(s, "cloud", 0.08, 0.43))
        if clouds:
            air = np.maximum(air, blur(union(clouds).astype(np.float32), max(1, 5 * u)) * sky)
        sun = find(regions, "sun moon disc sphere")
        air *= 1 - hard
        if sun:
            air *= 1 - blur(union(sun).astype(np.float32), max(1, 3 * u))
        else:
            air *= 1 - 0.32 * signal(s, "sun", 0.24, 0.55)
        if clouds:
            cloudy = union(clouds)
            if 0.035 < cloudy.mean() < 0.75:
                interior = cv2.distanceTransform(cloudy, cv2.DIST_L2, 5)
                air = np.maximum(air, smooth(interior, 3 * u, 20 * u) * sky)
        self.canopy = canopy * free * (1 - self.guard)
        rim = np.minimum(
            np.minimum(self.x, self.w - 1 - self.x),
            np.minimum(self.y, self.h - 1 - self.y),
        )
        self.canopy *= smooth(rim, 0, 15 * u)
        self.clouds = air * free * (1 - self.guard) * (1 - 0.85 * self.canopy)
        # Letter boxes need clearance from geometry to avoid copying letters.
        # Lighting can pass between strokes, without leaving a fixed rectangle.
        self.illuminate = air * (1 - fixed) * (1 - self.guard) * (1 - 0.85 * self.canopy)
        persistence = s.persistence
        drift = self.clouds * strength * u * (46 + 74 * persistence)
        # Cross-fading two moving samples can duplicate an opaque silhouette even
        # when its own velocity is zero. Keep the whole sampling path in the sky.
        contrast = cv2.morphologyEx(
            cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY), cv2.MORPH_GRADIENT, kernel(max(1, 2 * u))
        )
        occupied = (fixed > 0.12) | (self.canopy > 0.28) | (s.guard > 0.1) | (contrast > 72)
        clearance = cv2.distanceTransform(np.uint8(~occupied), cv2.DIST_L2, 5)
        # Each phase reaches half a displacement. Reserve an interpolation margin.
        drift = np.minimum(drift, 1.44 * np.maximum(clearance - 1, 0))
        self.info = {"directional_mean": round(float(persistence.mean()), 4)}
        self.drift = FlowField(drift, drift * -0.095) if self.clouds.mean() > 0.017 else None
        self.half = (max(12, self.w // 3), max(12, self.h // 3))
        self.phase = patch(self.half, 4 * self.x / self.w + 2.1 * self.y / self.h)
        self.skyveil = noise(self.half, 335, (5, 11), 5)
        self.fine = noise(self.half, 137, (9, 13), 3)
        self.layers = noise(self.half, 61, (4, 5))
        self.detail = noise(self.half, 801, (6, 14))
        self.fog = noise(self.half, 786, (3, 7))
        self.tempo = 0.65 + 0.42 * s.motion
        depth = s.depth if s.depth is not None else np.zeros_like(free)
        lum = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Haze and the pool of light between branches have a separate optical depth.
        ambient = blur(lum, max(2, 19 * u))
        self.far = 1 - smooth(depth, 0.26, 0.80)
        self.haze = (
            (0.26 + 0.52 * self.far + 0.22 * sky) * (1 - self.guard) * (1 - smooth(ambient, 226, 252) * 0.85)
        )
        mist = kind == "moving-mist"
        if mist:
            self.haze = self.haze * (0.31 + 0.69 * air)
        self.mist = mist
        self.haze *= free * smooth(self.h - 1 - self.y, 0, 0.054 * self.h) * smooth(self.y, 0, 0.028 * self.h)
        self.tone = np.percentile(s.image.reshape(-1, 3), 93, axis=0).astype(np.float32)
        self.tone = np.maximum(self.tone, 146)
        self.control = np.maximum.reduce([self.canopy, self.clouds, self.haze * (0.65 if mist else 0.18)])
        self.extra = {
            "anchored": self.fixed,
            "leaves": self.canopy,
            "wind": self.clouds,
            "air": self.haze,
        }
        self.back = s.image.astype(np.float32)
        self.painted = None
        if preserve_lines and not mist:
            self.painted = (1 - smooth(self.back.min(2), 206, 246)) * (0.35 + 0.65 * s.color)
            self.control = np.maximum(self.control, self.painted * 0.36)
        self.direction = (
            1.0 if np.mean(s.motion[:, : self.w // 2]) > np.mean(s.motion[:, self.w // 2 :]) else -1.0
        )
        self.angles = tau * (self.x / self.w - 0.12 * self.y / self.h)
        self.warm = (
            np.float32([1, 0.92, 0.7])
            if np.mean(s.image[:, :, 0]) > np.mean(s.image[:, :, 2])
            else np.float32([0.8, 0.93, 1.0])
        )

    def draw(self, p, a):
        u = self.unit * self.strength
        small = self.phase
        q = small - 2 * a
        g = (
            np.sin(q + 0.62 * self.layers)
            + 0.48 * np.sin(3 * a - 0.67 * small + 0.76 * self.fine)
            + 0.43 * np.sin(a - 1.25 * small)
        )
        gust = patch((self.w, self.h), g)
        dx = self.canopy * self.tempo * gust * 3.95 * u
        dy = (
            0.74
            * self.canopy
            * patch(
                (self.w, self.h),
                np.sin(3 * a - small - 1.5 * self.layers) + 0.8 * np.cos(2 * a + 0.9 * self.fine),
            )
            * u
        )
        plate = self.back
        if self.drift is not None:
            plate = self.drift.render(self.back, p)
        rgb = remap(plate, self.x - dx, self.y - dy)
        dapple = patch((self.w, self.h), self.fine * cos(a) + self.detail * sin(a))
        rgb *= 1 + (0.056 * self.strength * self.canopy * (dapple + 0.68 * gust))[..., None]
        # The two fog banks pass each other. Their tile length matches one full cycle.
        fog = translate(self.fog, self.direction * p)
        nearer = 0.5 * translate(self.detail, self.direction * 2 * p)
        amount = patch((self.w, self.h), smooth(fog + nearer, -0.75, 1.65))
        opacity = self.haze * (amount - 0.20) * self.strength * (0.16 if self.mist else 0.026)
        rgb += (self.tone - rgb) * opacity[..., None]
        if self.drift is not None:
            # A linear ramp looks stationary under symmetric flow interpolation.
            # A second moving layer changes optical depth without moving the horizon.
            volume = translate(self.skyveil, p)
            light = patch((self.w, self.h), np.tanh(0.64 * volume + 0.43 * fog))
            shade = light * self.illuminate * self.strength
            rgb += shade[..., None] * (self.warm * 16 + 0.032 * rgb)
        stripe = np.clip(0.5 + 0.5 * np.sin(self.angles - a + 0.35 * gust), 0, 1)
        glow = self.canopy * (0.026 * stripe + 0.052 * stripe**10) * self.strength
        rgb += (255 - rgb) * glow[..., None] * self.warm
        if self.painted is not None:
            sun = self.painted * self.strength * (0.54 * np.sin(self.angles - a) + 0.33 * dapple)
            rgb *= (1 + 0.17 * sun)[..., None]
            rgb += (255 - rgb) * (0.19 * np.maximum(sun, 0))[..., None] * self.warm
        return rgb
