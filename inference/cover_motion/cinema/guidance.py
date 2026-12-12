"""Translate a predicted local action into a continuous loop in the original image."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur
from ..studio.ambient import hard_objects, print_strokes
from ..studio.core import Scene, advect, kernel, patch, remap, smooth
from ..studio.water import TideScene
from .print_light import caption_margin
from .roles import POINTS
from .shore import crest_angle
from .weather import noise, print_rules, translate


def local_mean(field, r):
    return cv2.boxFilter(
        field, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE
    )


def refine(guide, signal, radius):
    """Guided upsampling with a local linear model. Keep soft edges at the patch scale."""
    r = max(1, round(radius))
    g = guide.astype(np.float32)
    mean = local_mean(g, r)
    avg = local_mean(signal, r)
    cov = local_mean(signal * g, r) - avg * mean
    var = local_mean(g * g, r) - mean * mean
    a = cov / (var + 81)
    result = local_mean(a, r) * g + local_mean(avg - a * mean, r)
    return result.clip(0, 1)


def strong_lines(gray, u):
    """A long connected edge is evidence for a frame or a pole. Scattered texture isn't."""
    bars = np.zeros_like(gray)
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if segments is None:
        return bars
    for x, y, a, b in segments.reshape(-1, 4):
        if np.hypot(a - x, b - y) > max(16, 57 * u):
            cv2.line(
                bars,
                (round(float(x)), round(float(y))),
                (round(float(a)), round(float(b))),
                1,
                max(2, round(5 * u)),
            )
    return bars


def trunk_mask(gray, trunk, u):
    """Keep the load-bearing stems while still letting their upper foliage move."""
    if trunk.max() < 3.5:
        return np.zeros_like(gray)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel(20 * u))
    high = (trunk > 3.5) & (gray < 105) & (background - gray > 15)
    solid = cv2.morphologyEx(np.uint8(high), cv2.MORPH_OPEN, kernel(2.6 * u))
    line = np.zeros_like(solid)
    length = max(12, round(21 * u))
    for a in [0, 0.34, -0.34]:
        stencil = np.zeros((2 * length + 1, 2 * length + 1), np.uint8)
        off = round(a * length)
        cv2.line(
            stencil,
            (length - off, 0),
            (length + off, 2 * length),
            1,
            max(1, round(2 * u)),
        )
        vertical = cv2.morphologyEx(solid, cv2.MORPH_OPEN, stencil)
        line |= vertical
    return cv2.dilate(line, kernel(13 * u)).astype(np.float32)


def support(s, evidence, action, field):
    """Limit sampling as well as compositing. A held destination must not be copied into its neighbor."""
    u = s.unit
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    bars = print_rules(s.image, u)
    locks = np.maximum.reduce([s.guard, caption_margin(s), bars.astype(np.float32)])
    if action in ("light", "orbit"):
        locks = np.maximum(print_strokes(s), caption_margin(s))
    if action in ("air", "wind", "water"):
        lines = strong_lines(gray, u)
        if action == "air":
            lines = np.maximum(lines, hard_objects(s))
        locks = np.maximum(locks, lines)
        # Allow the sky in gaps between branches. Protect the interior of a
        # dark subject or a facade even if the outline was lost at 36x36.
        hard = np.maximum.reduce(
            [evidence.actors[k] for k in ("person", "hard", "face")]
        )
        solid = patch(s.grid, hard)
        locks = np.maximum(
            locks, smooth(solid, 0.48, 0.85) * (1 - smooth(field, 0.35, 0.74))
        )
    if action == "wind":
        trunk = patch(s.grid, evidence.details["trunk"])
        # A tall tree and its leaves may both match the trunk detector.
        locks = np.maximum(
            locks, smooth(trunk, 4.1, 6.5) * (1 - smooth(field, 0.55, 0.88))
        )
    if action == "water":
        # Pebbles visible through the water are easily mistaken for ripples.
        # Compare the learned role, the material and the edit itself.
        wet = patch(s.grid, evidence.actors["water"])
        crest = s.field("waves")
        plausible = np.maximum(smooth(wet, 0.13, 0.52), smooth(crest, 0.16, 0.29))
        locks = np.maximum(locks, 1 - plausible)
        if s.score("snow") > 0.40:
            # A white bank and its reflection share the same patch. Keep the
            # connected, nearly neutral snow and let narrow sun glints pass.
            low = s.image.min(2)
            pale = np.uint8((low > 133) & (s.image.max(2) - low < 89))
            snow = cv2.morphologyEx(pale, cv2.MORPH_OPEN, kernel(6 * u))
            count, ids, stats, _ = cv2.connectedComponentsWithStats(snow)
            bank = (stats[:, 2] > s.grid[0] * 0.18) | (stats[:, 4] > 0.008 * snow.size)
            bank[0] = False
            if count > 1:
                locks = np.maximum(
                    locks, cv2.dilate(bank[ids].astype(np.uint8), kernel(8 * u))
                )
    fixed = patch(s.grid, evidence.points[-1])
    held = smooth(fixed, 0.48, 0.90)
    if action in ("light", "orbit"):
        soft = blur(field, max(1.0, 16 * u))
        return smooth(soft, 0.035, max(0.32, np.percentile(soft, 98))), np.maximum(
            held * 0.45, locks
        )
    locks = np.maximum(locks, held)
    peak = np.percentile(field[::3, ::3], 98)
    weight = refine(gray, field, 10 * u)
    coverage = smooth(weight, 0.16 * peak, max(0.33, 0.70 * peak))
    if action == "air":
        # Let a broad change of exposure reach behind typography, but
        # leave a soft clearance around the ink to avoid rectangular holes.
        locks = np.maximum(locks, blur(locks, max(1, 6 * u)))
        sky = np.maximum(s.field("sky"), patch(s.grid, evidence.actors["cloud"]))
        coverage = np.maximum(coverage, 0.75 * smooth(sky, 0.27, 0.74))
        coverage = refine(gray, coverage, 13 * u)
    elif action == "wind":
        handles = smooth(patch(s.grid, evidence.actors["leaf"]), 0.25, 0.71)
        coverage *= 0.78 + 0.22 * handles
    return coverage, locks.astype(np.float32)


def background(image, known):
    """Fill hidden low-frequency texture by normalized filtering from coarse to fine."""
    rgb = image.astype(np.float32)
    acc = np.dstack((rgb * known[..., None], known))
    levels = [acc]
    while min(levels[-1].shape[:2]) > 8:
        levels.append(cv2.pyrDown(levels[-1]))
    mean = acc.mean((0, 1))
    result = mean[:3] / max(float(mean[3]), 1e-6)
    for z in reversed(levels):
        if result.ndim == 3:
            result = cv2.pyrUp(result, dstsize=z.shape[:2][::-1])
        result = z[:, :, :3] + (1 - z[:, :, 3:]) * result
    return result


class Drift(Scene):
    """Pass a textured layer through a fixed opening. Sample only the reconstructed material."""

    def __init__(self, image, strength, power, locks, vx=1.0, vy=0.0):
        super().__init__(image, strength, "air-current", locks)
        u = self.unit
        h, w = self.h, self.w
        # Clouds can travel behind an antenna. An overlaid silhouette must be
        # excluded from both half-offset texture samples, even when it is thin.
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel(max(1, 1.6 * u)))
        sharp = smooth(contrast.astype(np.float32), 51, 117)
        # A saturated dot can blend into the sky in grayscale. Distinguish
        # local chroma changes from the softer luminance pattern of clouds.
        rgb = image.astype(np.float32)
        difference = rgb - local_mean(rgb, max(2, round(11 * u)))
        detail = difference.max(2) - difference.min(2)
        chroma = smooth(detail, 47, 104)
        fixed = np.maximum.reduce((locks, sharp, chroma))
        self.control = power * (1 - fixed)
        clean = cv2.erode(self.control, kernel(2 * u))
        # Transport only source pixels supported by the material. Treat a
        # missing sample as no displacement, never as an extrapolated color.
        valid = smooth(clean, 0.32, 0.72)
        self.texture = np.dstack((rgb * valid[..., None], valid))
        density = local_mean(valid, max(3, round(25 * u)))
        self.density = smooth(density, 0.11, 0.40)
        self.base = rgb
        self.mask = self.control[..., None]
        self.shape = (max(16, w // 3), max(16, h // 3))
        y, x = np.indices(self.shape[::-1], np.float32)
        self.phase = tau * (x / self.shape[0] + 0.37 * y / self.shape[1])
        self.fog = noise(self.shape, 401, (3, 6))
        # The distance between the two half cycles is constant at a given
        # height. Perspective changes gradually instead of kinking at a mask.
        travel = u * strength * (65 + 21 * np.cos(3 * self.y / h))
        self.tx, self.ty = travel * vx, travel * vy
        hi = np.percentile(self.base[::4, ::4], 92, axis=(0, 1)).astype(np.float32)
        self.tone = np.maximum(hi, 102)
        self.extra["air"] = self.control

    def draw(self, p, a):
        f = self.phase
        size = (self.w, self.h)
        speed = self.unit * self.strength
        x = self.x - speed * patch(size, 4.0 * np.sin(f - a))
        y = self.y - speed * patch(
            size, 4.4 * np.cos(1.2 * f - a) + 1.4 * np.sin(1.6 * f - 2 * a)
        )
        x += (0.5 - p) * self.tx
        y += (0.5 - p) * self.ty
        one = remap(self.texture, x, y)
        shift = 0.5 if p < 0.5 else -0.5
        two = remap(self.texture, x - shift * self.tx, y - shift * self.ty)
        w = 0.5 - 0.5 * cos(a)
        mixed = cv2.addWeighted(one, w, two, 1 - w, 0)
        change = mixed[..., :3] - self.base * mixed[..., 3:]
        # A second thin layer makes motion visible on smooth fog. It uses
        # the source's own highlights, not an animation pasted over the frame.
        light = patch(size, np.tanh(0.92 * translate(self.fog, p)))
        shade = self.strength * self.density * (0.138 * light + 0.04 * np.sin(2 * a))
        change += shade[..., None] * (self.tone * 0.77 - 0.36 * (self.base + change))
        return self.base + change * self.mask


def soften(power, locks, width):
    space = cv2.distanceTransform(np.uint8(locks < 0.12), cv2.DIST_L2, 5)
    return power * (1 - locks) * smooth(space, 1, max(3, width))


def water_field(s, strength, power, locks):
    """Share wave optics with the shore renderer. Only the predicted water is active."""
    tide = TideScene(s, strength)
    u = s.unit
    field = soften(power, locks, (12 + 5 * strength) * u)
    wet = field * (0.53 + 0.47 * smooth(s.field("water"), 0.06, 0.43))
    upper = np.flatnonzero(np.mean(wet, axis=1) > 0.035)
    tide.angle = crest_angle(s.image, wet)
    horizon = int(upper[0]) if upper.size else 0
    tide.wavefronts(horizon, wet)
    tide.amp = (
        wet * u * strength * (0.75 + 0.67 * tide.depth) * (0.88 + 0.30 * s.motion)
    )
    tide.guard = locks
    tide.water = wet
    tide.control = wet
    tide.breeze = tide.cloud = tide.illumination = np.zeros_like(field)
    tide.raft = None
    tide.name = "water-current"
    tide.extra = {"water": wet}
    tide.info = {"shore": horizon, "water_angle_deg": float(np.degrees(tide.angle))}
    return tide


class Flex(Scene):
    """Low-frequency motion with a delayed response at the ends of a flexible object."""

    def __init__(
        self, image, strength, power, locks, action, vx=1.0, vy=0.0, layer=None
    ):
        self.layer = layer
        if layer is not None:
            locks = np.maximum(locks, layer[-1])
        super().__init__(image, strength, "local-" + action, locks)
        u = self.unit
        self.action = action
        self.control = soften(power, locks, (16 + 8 * strength) * u)
        size = max(16, self.w // 3), max(16, self.h // 3)
        y, x = np.indices(size[::-1], np.float32)
        x /= size[0]
        y /= size[1]
        self.vx, self.vy = vx, vy
        cross = y * vx - x * vy
        along = x * vx + y * vy
        drift = noise(size, 571, (3, 3), 2)
        self.phase = tau * (0.75 * along - 0.43 * cross) + 0.33 * drift
        self.sway = tau * (1.16 * cross + 0.92 * along) + 0.56 * drift
        self.amp = self.control * strength * u
        self.extra["support"] = self.control

    def draw(self, p, a):
        scale = self.amp
        size = (self.w, self.h)
        if self.action == "body":
            gx = 7.3 * sin(a) + 1.7 * np.sin(self.phase * 0.43 - 2 * a)
            gy = 2.1 * np.sin(a + 0.54 + self.sway * 0.12)
        elif self.action == "flow":
            gx = 9.3 * np.sin(self.phase - a) + 3.3 * np.sin(self.sway - 2 * a)
            gy = 7.2 * np.cos(self.phase - a) + 3.9 * np.cos(1.43 * self.sway - 2 * a)
        else:
            gx = 6.7 * np.sin(self.phase - 2 * a) + 2.9 * np.cos(self.sway - a)
            gy = 1.6 * np.cos(1.42 * self.sway - 3 * a) - 0.041 * gx**2
        dx = patch(size, gx * self.vx - gy * self.vy) * scale
        dy = patch(size, gy * self.vx + gx * self.vy) * scale
        if self.layer is not None:
            from .stencil import print_motion

            return print_motion(self.layer, self.x, self.y, dx, dy, self.strength)
        return advect(self.image, self.x, self.y, dx, dy, self.strength).astype(
            np.float32
        )


class MovingLight(Scene):
    """Modulate existing emitters and their bloom, preserving the geometry of printed outlines."""

    def __init__(
        self, image, strength, power, locks, *, orbit=False, direction=(1.0, 0.2)
    ):
        super().__init__(
            image, strength, "local-orbit" if orbit else "local-light", locks
        )
        u = self.unit
        self.original = image.astype(np.float32)
        v = self.original.max(2)
        color = v - self.original.min(2)
        field = power * (1 - locks)
        # Faint lines need a local threshold. Compute the halo once instead
        # of blurring a modulated image independently for each video frame.
        low, high = np.percentile(
            v[field > 0.25] if field.max() > 0.25 else v, (22, 99.5)
        )
        amount = smooth(v, low, max(low + 30, high))
        local = smooth(v - blur(v, max(1, 8 * u)), 5, 49)
        hot = (0.18 + 0.54 * amount + 0.41 * local) * (
            0.85 + 0.30 * smooth(color, 20, 125)
        )
        ink = field * hot
        scale = max(0.13, float(np.percentile(ink, 99.74)))
        self.control = np.minimum(1, ink / scale)
        self.extra["emission"] = self.control
        lit = self.control[..., None] * (0.68 * self.original + 67)
        close = blur(lit, max(0.7, 3 * u))
        broad = blur(lit, max(2, 12 * u))
        size = smooth(self.control.mean(), 0.02, 0.22)
        self.glow = (lit * 0.30 + close * 0.48 + broad * 0.62) * (0.88 - 0.44 * size)
        self.glow *= 0.86 + 0.14 * self.original / 255
        self.orbit = orbit
        y, x = np.nonzero(field > 0.48)
        if orbit:
            cx = np.mean(x) if x.size else self.w / 2
            cy = np.mean(y) if y.size else self.h / 2
            self.phase = np.arctan2(self.y - cy, self.x - cx)
            fade = smooth(np.hypot(self.x - cx, self.y - cy), 4 * u, 37 * u)
            self.glow *= fade[..., None]
        else:
            dx, dy = direction
            self.phase = tau * (self.x / self.w * dx + self.y / self.h * dy)
        self.fine = self.phase * 1.84 + 0.72 * noise((self.w, self.h), 137, (2, 3), 2)

    def draw(self, p, a):
        rise = np.maximum(np.cos(self.phase - a), 0)
        if self.orbit:
            wave = rise**4 - 0.11
        else:
            wave = rise**4 - 0.10 + 0.11 * np.cos(self.fine - a * 2)
        energy = wave * self.strength
        light = energy[..., None] * self.glow
        return (
            self.original
            + light * (1 - 0.78 * self.original / 255)
            + np.minimum(light, 0) * 0.57
        )


# Preserve specialized rigs with known pivots and phase relationships.
# Revisit broad sweep / texture effects when a more localized edit is available.
OPEN_EFFECTS = {
    "light-sweep",
    "ink-light",
    "canopy",
    "moving-mist",
    "atmosphere",
    "forest-light",
    "street-lights",
    "interior-light",
    "window-light",
    "floating-lights",
    "neon",
    "relief-light",
    "paper-motion",
    "pulse",
    "vortex",
    "rising-smoke",
    "shore",
    "tide",
    "drape",
}


# A motion model trained on painted regions can label a printed texture as
# liquid. When the point head instead finds illumination, preserve geometry.
PRINT_EFFECTS = {
    "color-bloom",
    "grain-flow",
    "ink-flex",
    "signal-line",
    "grounded",
    "radial-light",
    "cloud-drift",
}


def priority(points):
    flat = points[:-1].reshape(len(POINTS) - 1, -1)
    n = min(flat.shape[1], 12)
    top = np.partition(flat, -n, axis=1)[:, -n:].mean(1)
    return dict(zip(POINTS[:-1], map(float, top), strict=True))


def propose(s, e, scores):
    """Verify local prominence against a separate estimate of the depicted material."""
    peaks = {tag: float(field.max()) for tag, field in e.actors.items()}
    if (
        scores["body"] > 0.53
        and e.details["wing"].max() > 6.5
        and peaks["animal"] > 0.70
    ):
        return "wing"
    if (
        scores["body"] > 0.44
        and max(peaks["hair"], peaks["cloth"]) > 0.78
        and s.peak("figure") > 0.30
    ):
        return "cloth"
    if s.peak("face") > 0.49 and e.details["eye"].max() > 6.4:
        return "eye"
    if scores["air"] > 0.49 and peaks["person"] > 0.80 and s.peak("water") < 0.51:
        return "air"
    if (scores["water"] > 0.62 and max(s.peak("water"), peaks["water"]) > 0.61) or (
        scores["water"] > 0.40 and s.peak("waves") > 0.33 and s.peak("water") > 0.62
    ):
        return "water"
    plants = max(peaks["leaf"], peaks["flower"], peaks["tree"])
    if max(s.peak("foliage"), plants) > 0.60 and (
        scores["wind"] > max(0.36, scores["air"] * 0.93) or s.intent == "foliage"
    ):
        return "wind"
    if scores["air"] > 0.45 and (s.peak("sky") > 0.38 or peaks["cloud"] > 0.62):
        return "air"
    if scores["flow"] > 0.46 and scores["flow"] > scores["light"] * 0.76:
        return "flow"
    if scores["orbit"] > max(scores["light"] * 1.1, 0.64):
        return "orbit"
    if scores["light"] > 0.64:
        return "light"
    return ""


def build_field(s, action, strength, power, locks, direction=None):
    """Construct the same scene from either an inferred or an explicit instruction."""
    if action == "water":
        return water_field(s, strength, power, locks)
    if action in ("light", "orbit"):
        return MovingLight(
            s.image,
            strength,
            power,
            locks,
            orbit=action == "orbit",
            direction=direction or (1.0, 0.20),
        )
    vx, vy = direction or (1.0, 0.0)
    if action == "air":
        return Drift(s.image, strength, power, locks, vx, vy)
    if action not in ("wind", "flow", "body"):
        raise ValueError(f"Unsupported action {action!r}")
    from .stencil import screened_ink, separate

    layer = screened_ink(s.image) if action == "flow" else None
    if layer is None and direction is not None:
        layer = separate(s.image)
    return Flex(s.image, strength, power, locks, action, vx, vy, layer)


class Mobile(Scene):
    """Translate rigid artwork on parallel strings, with each top attachment fixed."""

    def __init__(self, s, strength, mask):
        from .matting import matte

        super().__init__(s.image, strength, "swing", s.guard)
        self.matte = self.cutout = mask
        self.base, self.layer = matte(s.image, mask, self.complete)
        self.control = self.layer[:, :, 3].copy()
        _, _, _, h = cv2.boundingRect(mask)
        body = np.flatnonzero(mask.sum(1) > 14 * self.unit)
        self.length = max(1, int(body[0]) if body.size else h * 0.67)
        self.arm = np.minimum(self.y, self.length)
        self.info["attachment_y"] = int(self.length)

    @staticmethod
    def complete(image, mask, radius):
        # The two sides of a long horizontal stripe can supply better
        # evidence for the hidden fill than the nearest row above it.
        outside = (1 - cv2.dilate(mask, kernel(radius))).astype(np.float32)
        low = background(image, outside)
        w = cv2.boundingRect(mask)[2]
        src = np.dstack((image * outside[..., None], outside))
        bank = cv2.blur(src, (max(9, round(1.5 * w)), 3))
        plate = bank[:, :, :3] / np.maximum(bank[:, :, 3:], 1e-5)
        return low + (plate - low) * (
            smooth(bank[:, :, 3:], 0.12, 0.55) * (1 - outside[..., None])
        )

    def draw(self, p, angle):
        from .objects import over, sample

        tilt = self.strength * (0.093 * sin(2 * angle) + 0.024 * sin(angle))
        # The common horizontal and vertical displacements follow an arc.
        sx = self.x - self.arm * sin(tilt)
        sy = self.y + self.arm * (1 - cos(tilt))
        return over(self.base, sample(self.layer, sx, sy))


def hanging(s, evidence, strength):
    """A thin vertical cord attached to the top border is a stronger cue than the painted scenery."""

    u, (w, h) = s.unit, s.grid
    gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
    for src in (gray, 255 - gray):
        # Only solid marks connected to the top edge are eligible.
        marks = np.uint8(src > 187)
        _, ids, stats, _ = cv2.connectedComponentsWithStats(marks)
        for index in np.unique(ids[0]):
            if not index:
                continue
            _, _, a, b, area = stats[index]
            if not (0.08 * w < a < 0.6 * w and 0.16 * h < b < 0.70 * h):
                continue
            if area < 0.002 * w * h or area > 0.13 * w * h:
                continue
            region = np.uint8(ids == index)
            top = region[: b // 3]
            if not (0.7 * u <= top.sum(1).mean() < 10 * u and top.sum() < 0.1 * area):
                continue
            if top.sum(0).max() < 0.9 * len(top) or s.guard[region > 0].mean() > 0.06:
                continue
            if np.median(region.sum(1)[b // 2 : b]) < 4 * u:
                continue
            free = np.maximum.reduce(
                [evidence.actors[key] for key in ("cloud", "cloth", "move")]
            )
            if np.mean(patch((w, h), free)[region > 0]) < 0.42:
                continue
            # Only close the area below the cord. A convex hull around the whole
            # illustration would pull a wedge of the background along with it.
            bottom = region[b // 3 :].copy()
            seal = cv2.morphologyEx(bottom, cv2.MORPH_CLOSE, kernel(max(1, 2 * u)))
            outline = cv2.findContours(
                seal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            cv2.drawContours(bottom, outline, -1, 1, -1)
            region[b // 3 :] = bottom
            return Mobile(s, strength, region)
    return None


class WingFold(Scene):
    """Contract two halves toward their common attachment without moving a surrounding frame."""

    def __init__(self, image, strength, power, locks):
        super().__init__(image, strength, "wing-fold", locks)
        field = soften(power, locks, (14 + 7 * strength) * self.unit)
        ys, xs = np.nonzero(field > 0.32)
        # For an oblique wing, estimate the span and the chord independently.
        if len(xs) < 10:
            self.control = np.zeros_like(power)
            return
        loc = np.stack((xs, ys), axis=1).astype(np.float32)
        mean, axes = cv2.PCACompute(loc, mean=None)
        ax, ay = axes[0]
        width = np.ptp((loc - mean) @ axes[0])
        across = ax * (self.x - mean[0, 0]) + ay * (self.y - mean[0, 1])
        self.chord = ax * (self.y - mean[0, 1]) - ay * (self.x - mean[0, 0])
        self.radius = np.minimum(1.0, abs(across) / max(1.0, 0.52 * width))
        self.axis = ax, ay
        self.control = field * smooth(self.radius, 0.08, 0.62)
        self.span = across
        self.info["joint"] = mean[0].round(1).tolist()
        self.extra["wing"] = self.control

    def draw(self, p, angle):
        ax, ay = self.axis
        t = 3 * angle - self.radius * 0.64 - self.chord * (0.003 / self.unit)
        phase = 0.50 - 0.5 * np.cos(t + 0.27 * np.sin(t))
        lift = self.control * phase * self.strength
        dx = lift * self.span * 0.122
        dy = lift * abs(self.span) * 0.067
        wing = advect(
            self.image,
            self.x,
            self.y,
            -ax * dx + ay * dy,
            -ay * dx - ax * dy,
            self.strength,
        )
        return wing.astype(np.float32) * (1 - 0.075 * lift[..., None])


class Together(Scene):
    """Layer two independent motions while respecting each region's own exclusions."""

    def __init__(self, main, secondary, action):
        guard = ((main.guard >= 1) & (secondary.guard >= 1)).astype(np.float32)
        super().__init__(main.image, main.strength, main.name, guard)
        self.primary = main
        self.secondary = secondary
        self.base = self.image.astype(np.float32)
        self.control = np.maximum(main.control, secondary.control)
        self.info = dict(
            main.info,
            secondary=action,
            secondary_area=float((secondary.control > 0.15).mean()),
        )
        self.extra = {**main.extra, "secondary": secondary.control}

    def draw(self, p, angle):
        rgb = self.base.copy()
        for layer in (self.primary, self.secondary):
            delta = layer.draw(p, angle) - self.base
            rgb += delta * (1 - layer.guard[..., None])
        return rgb


def complement(result, s, evidence, scores, primary):
    """Permit one more material when its support is distinct from the main region."""
    sources = {
        "air": ("cloud", "sky"),
        "water": ("water",),
        "wind": ("tree", "leaf", "flower"),
    }
    if primary not in sources or scores[primary] < 0.61 or result.strength == 0:
        return result
    for key in sorted(sources, key=scores.get, reverse=True):
        if key == primary or scores[key] < 0.67:
            continue
        point = evidence.points[POINTS.index(key)]
        visible = point > 0.40
        if visible.mean() < 0.026:
            continue
        material = np.maximum.reduce([evidence.actors[t] for t in sources[key]])
        if material[visible].mean() < 0.28:
            continue
        field = patch(s.grid, point)
        power, locks = support(s, evidence, key, field)
        if key == "wind":
            trunk = patch(s.grid, evidence.details["trunk"])
            gray = cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY)
            locks = np.maximum(locks, trunk_mask(gray, trunk, s.unit))
        # The moving part must never be sampled again in the second field.
        margin = cv2.dilate(
            np.uint8(result.control > 0.075), kernel(max(1, 5 * s.unit))
        )
        locks = np.maximum(locks, margin.astype(np.float32))
        power *= smooth(field, 0.15, 0.40)
        if np.mean((power > 0.50) & (locks < 0.12)) < 0.020:
            continue
        second = build_field(s, key, result.strength * 0.69, power, locks)
        if np.mean(second.control > 0.25) > 0.021:
            return Together(result, second, key)
    return result


def guided(scene, s, evidence, strength):
    if (
        scene.name in OPEN_EFFECTS | PRINT_EFFECTS | {"graphic-waves"}
        and evidence.details["bird"].max() > 10
        and evidence.points[POINTS.index("body")].max() > 0.30
    ):
        from .flock import flying_birds

        birds = flying_birds(s, evidence, strength)
        if birds is not None:
            birds.info.update(
                point_scores=priority(evidence.points),
                requested="flight",
                prior=scene.name,
            )
            return birds
    if scene.name not in OPEN_EFFECTS | PRINT_EFFECTS:
        return scene
    scores = priority(evidence.points)
    if scene.name == "drape":
        return apply_points(scene, s, evidence, strength, scores)
    if scores["orbit"] > 0.46 and evidence.actors["circle"].max() > 0.53:
        from .rotor import turning_part

        wheel = turning_part(s, evidence, strength)
        if (
            wheel is None
            and scores["orbit"] >= 0.60
            and evidence.actors["circle"].max() >= 0.68
        ):
            from .clockwork import clockwork

            wheel = clockwork(s, strength)
        if wheel is not None:
            wheel.info.update(point_scores=scores, requested="rotate", prior=scene.name)
            return wheel
    if (
        max(scores["orbit"], scores["flow"]) > 0.36
        and evidence.actors["circle"].max() > 0.50
    ):
        from .spiral import Spiral, spiral_center

        pivot = spiral_center(s.image, s.guard)
        if pivot is not None:
            coil = Spiral(s, strength, pivot)
            coil.info.update(point_scores=scores, requested="spiral", prior=scene.name)
            return coil
    if scores["body"] > 0.63 and scores["body"] >= max(scores.values()):
        from .stencil import SwayingPrint, separate

        layer = separate(s.image)
        if layer is not None:
            printed = SwayingPrint(s, strength, layer)
            printed.info.update(point_scores=scores, requested="body", prior=scene.name)
            return printed
    if scene.name not in OPEN_EFFECTS:
        return scene
    return apply_points(scene, s, evidence, strength, scores)


def apply_points(scene, s, evidence, strength, scores):
    if s.score("rain") > 0.5:
        from .rain import Beads, hanging_drops

        drops = hanging_drops(s)
        if drops:
            return Beads(s, strength, drops)
    if evidence.actors["cloud"].max() > 0.46 or evidence.actors["cloth"].max() > 0.58:
        hanging_scene = hanging(s, evidence, strength)
        if hanging_scene is not None:
            return hanging_scene
    request = propose(s, evidence, scores)
    scene.info["point_scores"] = {k: round(v, 4) for k, v in scores.items()}
    if not request:
        return scene
    action = {"eye": "light", "wing": "body", "cloth": "body"}.get(request, request)
    established = scene.name == "canopy" or (
        scene.name == "shore" and s.peak("water") >= 0.48
    )
    if established and action in ("light", "orbit") and request != "eye":
        return scene
    if scene.name == "drape" and request != "cloth":
        return scene
    point = patch(s.grid, evidence.points[POINTS.index(action)])
    if request == "eye":
        rgb = s.image.astype(np.float32)
        eye = patch(s.grid, evidence.details["eye"])
        sat = rgb.max(2) - rgb.min(2)
        accents = smooth(sat, 21, 74) * smooth(eye, 3.2, 5.6)
        if np.mean(accents > 0.40) < 0.00035 or np.mean(sat > 50) > 0.20:
            return scene
        power = smooth(blur(accents, max(0.5, 3 * s.unit)), 0.023, 0.3)
        locks = s.guard
    else:
        if request == "cloth":
            soft = np.maximum(evidence.actors["cloth"], evidence.actors["hair"])
            point = np.maximum(point, patch(s.grid, soft) * 0.88)
        power, locks = support(s, evidence, action, point)
        if request == "cloth":
            face = patch(s.grid, evidence.actors["face"])
            cloth = patch(s.grid, soft)
            power *= smooth(cloth, 0.19, 0.65)
            locks = np.maximum(locks, smooth(face - cloth, 0.08, 0.36))
        elif request == "wing":
            wing = patch(s.grid, evidence.details["wing"])
            power *= smooth(wing, 2.6, max(4, 0.57 * float(wing.max())))
    if np.mean((power > 0.5) & (locks < 0.15)) < (0.001 if request == "eye" else 0.007):
        return scene
    if request == "wing":
        result = WingFold(s.image, strength, power, locks)
    elif request == "air" and scene.name == "rising-smoke":
        result = build_field(s, action, strength, power, locks, (0.68, -0.60))
    else:
        result = build_field(s, action, strength, power, locks)
    if result.control.mean() < 0.003:
        return scene
    result.info.update(
        point_scores=scene.info["point_scores"], requested=request, prior=scene.name
    )
    return complement(result, s, evidence, scores, request)
