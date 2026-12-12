"""Lighting on rigid materials such as printed ink, metal or an architectural plate."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur
from ..studio.ambient import print_strokes
from ..studio.core import Scene, kernel, smooth
from .select import find, has


def faint_sweep(scene):
    """Estimate visible change before encoding a weak, lighting-only fallback."""
    if not scene.strength or scene.flow is not None:
        return False
    lo = scene.frame(0)[::3, ::3].copy()
    hi = lo.copy()
    for i in range(1, 6):
        rgb = scene.frame(i / 6)[::3, ::3]
        np.minimum(lo, rgb, out=lo)
        np.maximum(hi, rgb, out=hi)
    return np.mean((hi - lo).max(2) > 21 * scene.strength) < 0.105


class ReliefLight(Scene):
    """A moving light grazing the predicted relief, with the surface fixed."""

    def __init__(self, s, strength):
        super().__init__(s.image, strength, "relief-light", 0.50 * print_strokes(s))
        rgb = self.image.astype(np.float32)
        self.original = rgb
        u = self.unit
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Depth supplies the broad slopes. Fine pigment variation provides a
        # small local normal on engraved or printed features.
        height = blur(gray, max(1.0, 2.1 * u)) / 255
        if s.depth is not None:
            height = 0.28 * height + 0.72 * blur(s.depth, max(1.0, 6 * u))
        dx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3)
        scale = max(float(np.percentile(np.hypot(dx, dy)[::4, ::4], 88)), 0.045 / max(0.2, u))
        dx /= scale
        dy /= scale
        norm = np.sqrt(1 + dx * dx + dy * dy)
        self.nx, self.ny, self.nz = -dx / norm, -dy / norm, 1 / norm
        paper = np.median(rgb[::6, ::6], (0, 1)).astype(np.float32)
        pigment = abs(rgb - paper).max(2)
        if (pigment < 8).mean() > 0.54:
            mask = smooth(pigment, 14, 76)
            mask = np.maximum(mask, 0.6 * blur(mask, max(1, 3 * u)))
        else:
            mask = 0.62 + 0.38 * smooth(gray, 12, 153)
        self.control = mask * (0.74 + 0.33 * s.color)
        self.tint = np.float32([1.0, 0.92, 0.79]) if paper[0] > paper[2] else np.float32([0.81, 0.92, 1])
        self.track = tau * (0.61 * self.x / self.w - 0.37 * self.y / self.h + 0.14 * height)

    def draw(self, p, a):
        grazing = self.nx * cos(a) + self.ny * sin(a)
        key = 0.8 * grazing + 0.6 * self.nz
        highlight = np.maximum(0.0, 0.4472 * grazing + 0.8944 * self.nz) ** 22
        band = (0.5 + 0.5 * np.cos(self.track - a)) ** 6
        amount = self.strength * self.control
        shade = (0.25 * (key - 0.6 * self.nz) + 0.31 * (band - 0.41)) * amount
        light = (0.29 * highlight + 0.10 * band) * amount
        rgb = self.original
        return rgb * (1 + np.minimum(0, shade)[..., None]) + (255 - rgb) * (
            (light + np.maximum(0, shade))[..., None] * self.tint
        )


class Sheen(Scene):
    """Let the illumination change while preserving every source coordinate."""

    def __init__(self, s, strength, part=None, *, architecture=False):
        super().__init__(s.image, strength, "sheen", print_strokes(s))
        rgb = self.image.astype(np.float32)
        self.orig = rgb
        u = self.unit
        self.radial = False
        self.phase = tau * (self.x / self.w - 0.17 * self.y / self.h)
        if part is not None:
            self.info["parts"] = [part.label]
            self.control = blur(part.mask.astype(np.float32), max(0.55, 1.1 * u))
            if has(part, "disc disk cd record vinyl dial"):
                x, y, w, h = cv2.boundingRect(part.mask)
                self.name = "diffraction"
                self.radial = True
                ax = (self.x - x) * 2 / w - 1
                ay = (self.y - y) * 2 / h - 1
                self.phase = np.arctan2(ay, ax)
                self.radius = np.hypot(ax, ay)
                self.control *= smooth(self.radius, 0.08, 0.115) * (1 - smooth(self.radius, 0.98, 1.04))
                # Printed grooves change reflectance too. Keep only a small
                # attenuation over the text so that highlights stay continuous.
                self.guard *= 0.22
            else:
                self.control *= 0.25 + 0.75 * (1 - rgb.min(2) / 255)
        elif architecture:
            self.name = "window-sheen"
            self.control = np.maximum(s.field("sky"), s.field("water"))
            self.control *= 0.65 + 0.35 * s.color
            self.guard = np.maximum(self.guard, smooth(rgb.min(2), 228, 249))
        else:
            paper = np.median(rgb[::5, ::5], axis=(0, 1))
            difference = abs(rgb - paper).max(2)
            self.control = smooth(difference, 25, 92)
            if (difference > 60).mean() < 0.005:
                # Low-contrast paper needs a smaller tone scale. A fixed
                # cutoff can leave only one or two moving pixels.
                self.control = np.maximum(self.control, 0.12 + 0.48 * smooth(difference, 5, 36))
        # A large OCR rectangle can cover a line drawing. Geometry is
        # already locked here, so allow moderate lighting on those strokes.
        if not architecture and not self.radial and self.guard.mean() > 0.12:
            self.guard *= 0.32
        self.reflect = blur(self.control, max(1, 5.0 * u))
        self.tint = (
            np.float32([0.91, 0.97, 1.0])
            if rgb[:, :, 2].mean() > rgb[:, :, 0].mean()
            else np.float32([1.0, 0.9, 0.77])
        )

    def draw(self, p, a):
        q = self.phase - a
        gain = min(self.strength, 1.4)
        if self.radial:
            lobe = np.cos(q + 0.07 * np.sin(self.radius * 21)) ** 14
            # Angularly separated color bands, one revolution every loop.
            tint = 0.61 + 0.39 * np.cos(
                q[..., None] * 6 + self.radius[..., None] * 3.5 + np.float32([0.0, 2.1, 4.2])
            )
            edge = np.maximum(np.cos(2 * q + 0.41), 0) ** 62
            light = 0.65 * lobe[..., None] * tint + 0.18 * edge[..., None]
            return self.orig + (255 - self.orig) * light * (self.control * gain)[..., None]
        sweep = (0.5 + 0.5 * np.cos(q)) ** 9
        bands = (0.5 + 0.5 * np.cos(self.phase * 4 - 3 * a)) ** 10
        bright = 0.55 * sweep + 0.15 * bands
        strength = self.control * gain
        dim = 0.21 * strength * (1 - sweep)
        light = bright * strength
        bloom = 0.09 * gain * self.reflect * sweep
        rgb = self.orig * (1 - dim[..., None])
        return rgb + (255 - rgb) * ((light + bloom)[..., None] * self.tint)


def hard_surface(s, regions, strength, proposed):
    """Require compatible geometry as well as a semantic cue before overriding."""
    if s.intent == "spin":
        for item in find(regions, "disc disk cd record vinyl dial"):
            _, _, width, height = cv2.boundingRect(item.mask)
            # The student's disc label requires both a measured rim and patch agreement.
            verified = getattr(s, "student", False) and item.label == "disc" and item.quality >= 0.50
            if (
                (verified or item.quality > 0.65)
                and 0.79 < width / height < 1.24
                and 0.04 < item.mask.mean() < 0.86
            ):
                scene = Sheen(s, strength, item)
                for tab in find(regions, "tab"):
                    scene.guard = np.maximum(scene.guard, cv2.dilate(tab.mask, kernel(max(1, 2 * s.unit))))
                return scene
    if s.intent == "print":
        for item in find(regions, "line barcode bar code stripe"):
            if 0.05 < item.mask.mean() < 0.86 and s.guard.mean() < 0.38:
                return Sheen(s, strength, item)
        if proposed.name in (
            "feather",
            "rising-fire",
            "rising-smoke",
            "paper-motion",
            "texture-glide",
        ):
            return Sheen(s, strength)
    # A supporting wall and floor may frame a moving paint layer. Defer to
    # the filament detector before assigning a rigid architectural surface.
    if s.intent == "drip" and find(regions, "dripping drop drip paint ink"):
        return None
    if proposed.name in ("paper-motion", "texture-glide", "floating-lights"):
        walls = find(regions, "step stair railing balcony floor building roof wall")
        if len(walls) >= 2 and max(s.peak("sky"), s.peak("water")) > 0.21:
            return Sheen(s, strength, architecture=True)
    return None


def caption_margin(s):
    """A horizontal change to a nearly uniform typeset strip at the top or bottom."""
    rgb = s.image.astype(np.float32)
    h, w = rgb.shape[:2]
    result = np.zeros((h, w), np.float32)
    for pixels, guard, out in [
        (rgb, s.detected, result),
        (rgb[::-1], s.detected[::-1], result[::-1]),
    ]:
        # Require both a sustained band of paper and a visible printed label.
        tone = np.median(pixels[: max(3, h // 12) : 3, ::4], (0, 1))
        if np.max(tone) < 211 or np.ptp(tone) > 32:
            continue
        intensity = np.median(pixels[:, ::4], axis=2)
        half = max(2, round(h * 0.005))
        edge = np.median(intensity[: -2 * half] - intensity[2 * half :], axis=1)
        candidates = np.flatnonzero(edge > 7.5) + half
        for end in candidates:
            if not h * 0.08 < end < h * 0.40:
                continue
            same = abs(pixels[:end:4, ::4] - tone).max(2) < 20
            if same.mean() > 0.78 and guard[:end].any():
                out[:end] = 1
                break
    return result


def regular_dots(image, u):
    """Protect a printed point grid only where rows and columns intersect."""
    white = np.uint8(image.min(2) > 220)
    _, ids, stats, centers = cv2.connectedComponentsWithStats(white)
    _, _, w, h, size = stats.T
    dots = (h > 4 * u) & (h < 22 * u) & (w > 0.7 * h) & (w < 1.4 * h) & (size > 0.52 * w * h)
    dots[0] = False
    if dots.sum() < 9:
        return np.zeros_like(white)
    window = np.ones(max(1, round(u * 2)) * 2 + 1, np.int32)
    for axis in (0, 1):
        idx = np.rint(centers[:, axis]).astype(np.int32)
        count = np.bincount(idx[dots], minlength=image.shape[1 - axis])
        dots &= np.convolve(count, window, "same")[idx] >= 3
    if dots.sum() < 9:
        return np.zeros_like(white)
    return np.uint8(dots[ids])


def border(image):
    """Find a light paper mat around an inset, allowing a separate dark outer sleeve."""
    h, w = image.shape[:2]
    paper = image.min(2) > 223
    if paper.mean() < 0.16:
        return None

    # Remove only the contiguous outer sleeve. A fixed crop would cut
    # into the illustration on scans with a narrow white mat.
    def interior(profile):
        dark = profile < 0.59
        white = np.flatnonzero(~dark)
        if not white.size:
            return white
        return np.flatnonzero(dark[white[0] : white[-1] + 1]) + white[0]

    x = interior(paper.mean(0))
    y = interior(paper.mean(1))
    if not x.size or not y.size or np.ptp(x) < 0.32 * w or np.ptp(y) < 0.32 * h:
        return None
    view = np.zeros_like(paper, np.uint8)
    view[y[0] : y[-1] + 1, x[0] : x[-1] + 1] = 1
    edge = max(2, round(0.026 * min(w, h)))
    ring = cv2.dilate(view, kernel(edge)) - view
    if paper[ring > 0].mean() < 0.83 or paper[view > 0].mean() > 0.29:
        return None
    return view


def inset_window(s, view):
    """Look for a tall illuminated opening within an architectural print."""
    if view is None:
        return None
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    inside = cv2.erode(view, kernel(max(1, 5 * s.unit)))
    hot = np.uint8(gray > 200) & inside & np.uint8(s.guard < 0.1)
    _, _, stats, _ = cv2.connectedComponentsWithStats(hot)
    options = [
        (area, (x, y, w, h))
        for x, y, w, h, area in stats[1:].tolist()
        if 0.0015 * gray.size < area < 0.1 * gray.size
        and h > 0.06 * gray.shape[0]
        and 0.22 < w / h < 0.94
        and area > 0.57 * w * h
    ]
    return max(options)[1] if options else None


def pin_print(scene, detector):
    """Keep the type used for compositing independent of motion classification."""
    u = scene.unit
    image = scene.image
    if scene.name in ("paper-motion", "color-bloom") and detector and scene.guard.mean() < 0.1:
        words = detector.oblique(image)
        if words.any():
            space = cv2.distanceTransform(1 - words, cv2.DIST_L2, 5)
            scene.guard = np.maximum(scene.guard, 1 - smooth(space, 1.5 * u, 6 * u))
            taper = smooth(space, 2 * u, (20 + 12 * scene.strength) * u)
            if scene.name == "color-bloom":
                # The angular displacement grows farther from the pivot.
                reach = (0.25 * np.hypot(scene.dx, scene.dy) + 3.1 * u) * scene.power
                taper = np.minimum(taper, (space - 1).clip(0) / np.maximum(reach, 1))
                scene.power *= taper
            scene.control *= taper
            scene.info["diagonal_type"] = True
    if scene.name in ("paper-motion", "floating-lights"):
        view = border(image)
        if view is not None:
            depth = cv2.distanceTransform(view, cv2.DIST_L2, 5)
            taper = smooth(depth, 2 * u, 27 * u)
            scene.guard = np.maximum(scene.guard, 1 - taper)
            scene.control *= taper
    if scene.name not in ("shore", "tide", "rain-shore", "paper-motion", "canopy", "stem", "moving-mist"):
        return
    label = detector.overprint(image) if detector else np.zeros(image.shape[:2], np.uint8)
    if scene.name in ("shore", "tide", "rain-shore"):
        label = np.maximum(label, regular_dots(image, u))
    if not label.any():
        return
    light = image.min(2)
    line = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, kernel(max(2, 6 * u)))
    ink = label & np.uint8((light > 170) & (line > 49))
    if not ink.any():
        return
    distance = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
    protect = 1 - smooth(distance, 2.2 * u, 10 * u)
    scene.guard = np.maximum(scene.guard, protect)
    scene.extra["overprint"] = protect
    if scene.name in ("shore", "tide", "rain-shore") and hasattr(scene, "amp"):
        scene.amp *= smooth(distance, 1.5 * u, 18 * u)
