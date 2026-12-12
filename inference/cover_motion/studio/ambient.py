"""Route the remaining scene families and preserve rigid areas when evidence is weak."""

from math import cos, sin, tau

import cv2
import numpy as np

from inference.motion_field import FlowField

from ..planner import blur
from .core import Scene, advect, kernel, smooth
from .flame import FlameScene, RisingNoise, flame_sources
from .graphics import CurrentScene, DiscScene, SpectrumScene, disk, spectrum
from .lenses import lenses
from .painting import GlintScene, QuillScene, ShaftScene, bright_opening, speckle_mask
from .print_art import PrintScene, TraceScene, horizontal_trace
from .shapes import EmberMark, OrbitScene, PaperScene, emblem, find_sun, paper_shape
from .snow import SnowScene
from .transport import TransportScene, identify_flow
from .water import SwellScene, TideScene


def print_strokes(s):
    """Use boxes for geometry, but keep only the contrasting ink out of the moving light."""
    if not s.guard.any():
        return s.guard
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    size = kernel(max(2, 6 * s.unit))
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, size)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, size)
    stroke = smooth(cv2.max(bright, dark).astype(np.float32), 21, 65) * s.guard
    return np.maximum(stroke, blur(stroke, max(0.55, s.unit)))


def hard_objects(s):
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    u = s.unit
    # Tall slender structures and their crossbars are easily lost on the patch grid.
    ridge = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel(7 * u))
    lines = ((ridge > 21) & (s.field("sky") > 0.16)).astype(np.uint8)
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, kernel(3 * u))
    _, idx, stats, _ = cv2.connectedComponentsWithStats(lines)
    _, _, w, h, _ = stats.T
    keep = (h > 32 * u) & (h > 1.56 * w)
    keep[0] = False
    tower = cv2.dilate(keep[idx].astype(np.uint8), kernel(10 * u))
    return tower


def ruled_surface(gray):
    h, w = gray.shape
    edge = cv2.Canny(gray, 55, 150)
    rows = cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((1, max(5, round(w * 0.05))), np.uint8))
    cols = cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((max(5, round(h * 0.05)), 1), np.uint8))
    return np.count_nonzero(rows) / w + np.count_nonzero(cols) / h > 6


class AtmosphereScene(Scene):
    """Cloud advection, canopy motion and light, with spatially anchored foreground edges."""

    def __init__(self, s, strength, *, fixed_lines=False):
        super().__init__(s.image, strength, "atmosphere", print_strokes(s))
        h, w = self.h, self.w
        x, y = self.x / w, self.y / h
        u = s.unit
        lum = self.image.mean(2, dtype=np.float32)
        sky = s.field("sky")
        static = hard_objects(s)
        rigid = np.maximum.reduce([s.field(k) for k in ("building", "face", "type", "mountain")])
        distance = cv2.distanceTransform(((s.guard < 0.12) & (static == 0)).astype(np.uint8), cv2.DIST_L2, 5)
        taper = smooth(distance, 0, u * (18 + 15 * strength))
        clearance = cv2.distanceTransform(1 - static, cv2.DIST_L2, 5)
        exposure = smooth(clearance, 0, 23 * u)
        available = blur((1 - smooth(rigid, 0.12, 0.44)) * taper, max(0.6, 3 * u))
        self.wind = smooth(s.field("foliage"), 0.23, 0.71) * available * (0.31 + 0.74 * s.motion)
        self.cloud = smooth(sky, 0.25, 0.67) * smooth(s.field("cloud"), 0.08, 0.43) * available
        self.cloud *= 1 - smooth(s.field("sun"), 0.24, 0.62)
        self.light = (0.10 + 0.93 * s.color) * exposure * (1 - smooth(s.field("face"), 0.13, 0.49))
        self.flow = None
        self.transport = None
        self.mist = None
        self.tone = None
        self.shade = None
        self.bright = None
        self.phase = tau * (1.31 * x - 0.60 * y)
        self.drift = tau * (0.37 * x + 0.73 * y)
        self.haze = blur(self.image * smooth(lum, 112, 211)[..., None], max(u * 5.5, 0.85))
        if fixed_lines:
            self.wind.fill(0)
            self.cloud.fill(0)
            exposure *= smooth(249 - lum, 1, 73)
            self.light *= exposure
        elif s.peak("sky") > 0.47 and np.mean(self.cloud > 0.21) > 0.035:
            self.name = "cloud-drift"
            # Use the signed flow prior from the artist controls only in open sky.
            weights = cv2.resize(self.cloud, s.prediction.shape[1:][::-1], interpolation=cv2.INTER_AREA)
            raw = (s.prediction[:2] * weights).sum((1, 2)) / max(float(weights.sum()), 1e-4)
            direction = (
                raw / np.linalg.norm(raw)
                if np.linalg.norm(raw) > 0.055
                else np.array([1.0, -0.08], np.float32)
            )
            self.info["direction"] = np.round(direction, 3).tolist()
            velocity = self.cloud * strength * u * (28 + 21 * s.motion)
            phase = 0.50 + 0.27 * np.sin(self.phase) + 0.19 * np.cos(self.drift * 2.6)
            self.transport = FlowField(velocity * direction[0], velocity * direction[1], phase_mix=phase)
            self.base = blur(self.image.astype(np.float32), max(1, 2.55 * u))
            self.high = self.image - self.base
        elif s.score("fluid", "abstract", "line") > 0.26 and s.peak("face") < 0.25:
            self.flow = blur(s.motion * available, max(1.0, u * 5))
        if not fixed_lines and (
            (s.score("smoke", "forest") > 0.27 and s.peak("foliage") > 0.41) or self.transport is not None
        ):
            self.mist = RisingNoise((h // 2, w // 2), 49 * u, 21 * u, 2107)
            air = smooth(sky, 0.08, max(0.21, s.peak("sky") * 0.7))
            self.volume = air * exposure * (1 - smooth(rigid, 0.09, 0.40)) * (0.66 + 0.34 * s.color)
            if self.transport is None:
                self.name = "forest-light"
                self.volume = np.maximum(
                    self.volume, smooth(lum, 22, 124) * exposure * (1 - smooth(y, 0.64, 0.88)) * 0.67
                )
            self.tone = (
                np.array([0.88, 0.94, 1.0], np.float32)
                if np.mean(self.image[:, :, 2]) > np.mean(self.image[:, :, 0])
                else np.array([1.0, 0.85, 0.63], np.float32)
            )
        elif fixed_lines or s.peak("light") > 0.33 or s.score("light", "abstract", "glow", "music") > 0.25:
            # Image-derived highlights stay on the source, including fragmented glass and foil.
            self.name = "light-sweep"
            vivid = smooth(np.ptp(self.image.astype(np.float32), 2), 11, 76)
            self.shade = (0.45 + 0.58 * self.light) * exposure * (0.68 + 0.32 * vivid)
            self.bright = blur(smooth(lum, 0.2 * 255, 0.86 * 255), max(0.7, 1.55 * u))
            self.phase = tau * (x * 0.71 - y * 0.37)
        self.control = np.maximum.reduce([self.wind, self.cloud, 0.42 * self.light])
        if self.flow is not None:
            self.control = np.maximum(self.control, self.flow)
        if self.mist is not None:
            self.control = np.maximum(self.control, self.volume * 0.7)
        if self.shade is not None:
            self.control = np.maximum(self.control, self.shade)
        self.extra = {"clouds": self.cloud, "leaves": self.wind, "upright": static}

    def draw(self, p, angle):
        amp = self.strength
        u = self.unit * amp
        oscillate = np.sin(self.phase - 2 * angle)
        billow = np.cos(self.drift - angle)
        dx = self.wind * (3.67 * oscillate + 1.47 * billow) + self.cloud * (
            5.65 * sin(angle) + 1.62 * oscillate
        )
        dy = self.wind * (1.42 * np.cos(self.phase - angle) + 0.81 * sin(3 * angle)) + self.cloud * (
            1.38 * cos(angle)
        )
        if self.flow is not None:
            dx += self.flow * (4.1 * billow + 2.79 * oscillate)
            dy += self.flow * (3.86 * np.sin(self.drift - angle) - 1.7 * oscillate)
        dx, dy = self.steer(dx, dy, 0.34)
        if self.transport is not None:
            rgb = self.transport.render(self.base, p)
            rgb += advect(self.high, self.x, self.y, dx * u, dy * u, amp)
        else:
            rgb = advect(self.image, self.x, self.y, dx * u, dy * u, amp).astype(np.float32)
        gain = amp * self.light
        rgb *= (1 + gain * (0.076 * billow + 0.035 * oscillate))[..., None]
        rgb += self.haze * (gain * (0.054 + 0.097 * np.sin(self.phase + angle)))[..., None]
        if self.mist is not None:
            fog = cv2.resize(self.mist.at(p), (self.w, self.h))
            shafts = 0.51 * np.cos(self.drift * 1.65 - angle) + 0.24 * np.cos(3.7 * self.phase + angle)
            rgb += (
                (amp * self.volume * (0.54 * fog + 0.93 * shafts + 1.0))[..., None]
                * self.tone
                * (8 if self.transport is not None else 15)
            )
        if self.shade is not None:
            sweep = np.exp(7.0 * (np.cos(self.phase - angle) - 1))
            spark = np.exp(12.0 * (np.cos(2.35 * self.phase - 2 * angle) - 1))
            sparkle = (self.bright * sweep + 0.55 * spark * self.light) * self.shade
            rgb += self.haze * (amp * sparkle * 0.26)[..., None]
            rgb += (amp * sparkle)[..., None] * np.array([24.0, 27.0, 31.0], np.float32)
        return rgb


def ambient(s, strength):
    im = s.image
    student = s.source == "student"
    if s.score("snow") > (0.86 if student else 0.6) and max(s.peak("sky"), s.peak("foliage")) > 0.43:
        return SnowScene(s, strength)
    axis = horizontal_trace(im)
    if axis is not None and s.score("music", "line", "waves") > 0.30:
        return TraceScene(s, strength, axis)
    if s.detected.mean() > 0.39 or (
        s.detected.mean() > 0.17 and s.peak("type") > 0.47 and np.mean(im > 214) > 0.70
    ):
        return PrintScene(s, strength)
    if s.score("prism") > 0.30 or not s.context:
        spec = spectrum(im)
        if spec is not None:
            return SpectrumScene(s, strength, spec)
    if (s.score("sphere", "fluid") > 0.29 or (student and s.peak("sphere") > 0.21)) and s.score(
        "line", "abstract", "fluid"
    ) > 0.10:
        sphere = disk(im, metal=True)
        if sphere is not None:
            return CurrentScene(s, strength, sphere)
    if s.score("circle", "sun") > 0.27 or s.peak("sun") > 0.55:
        shape = disk(im)
        if shape is not None:
            return DiscScene(s, strength, shape)
    if s.score("sun", "moon") > (0.33 if student else 0.55):
        orb = find_sun(s)
        if orb is not None:
            return OrbitScene(s, strength, orb)
    specular = lenses(s, strength)
    if specular is not None:
        return specular
    if (s.score("feather") > 0.60 and s.peak("feather") > 0.10) or (
        student and s.peak("feather") > 0.34 and s.score("illustration") > 0.30
    ):
        return QuillScene(s, strength)
    has_window = s.score("window") > 0.29 or (s.peak("window") > 0.41 and s.score("building") > 0.30)
    if has_window and s.score("sand", "light", "building") > 0.28:
        opening = bright_opening(s)
        if opening is not None:
            return ShaftScene(s, strength, opening)
    # Water catching a warm sunrise often gives a secondary fire score.
    burning = s.score("fire") > (0.7 if student else 0.27) or (
        s.peak("fire") > 0.49 and s.score("abstract") < 0.25
    )
    if student and s.peak("mountain") > 0.70 and s.peak("water") < 0.28:
        burning = True
    if burning and s.score("water", "waves") < 0.86:
        flames = flame_sources(s)
        if flames:
            return FlameScene(s, strength, flames)
    drift = identify_flow(s)
    if drift is not None:
        return TransportScene(s, strength, *drift)
    if (
        s.score("fire") > 0.39 or (student and s.score("banner") > 0.24 and s.detected.mean() > 0.09)
    ) and s.peak("type") > 0.28:
        mark = emblem(s)
        if mark is not None:
            return EmberMark(s, strength, mark)
    v = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    if s.score("waves") > 0.57 and s.peak("water") < 0.44:
        return SwellScene(s, strength)
    if v.mean() > 211 and 4 < v.std() < 41 and s.score("fluid", "waves") > 0.20:
        return SwellScene(s, strength, pale=True)
    if (
        s.peak("water") > 0.43
        and s.maps["water"].mean() > 0.10
        and (s.score("water", "waves", "lake") > (0.24 if student else 0.06) or s.peak("water") > 0.65)
    ):
        return TideScene(s, strength)
    printed = paper_shape(s)
    if printed is not None:
        if s.peak("sky") > 0.5 and s.peak("type") > 0.23:
            return AtmosphereScene(s, strength, fixed_lines=True)
        return PaperScene(s, strength, printed)
    if ruled_surface(v):
        return AtmosphereScene(s, strength, fixed_lines=True)
    if (
        s.peak("building") < 0.47
        and not (student and s.peak("sky") > 0.43)
        and (
            s.score("glow", "stars", "space") > 0.33
            or (s.peak("type") < 0.32 and (s.score("abstract") > 0.33 or s.peak("light") > 0.54))
        )
    ):
        mask = speckle_mask(s)
        if 0.0004 < mask.mean() < 0.037 and cv2.connectedComponents(mask)[0] > 4:
            return GlintScene(s, strength, mask)
    return AtmosphereScene(s, strength)
