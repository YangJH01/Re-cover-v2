"""Motion on flat art. Follow the geometry of the marks without moving their outlines."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur
from ..studio.ambient import print_strokes
from ..studio.core import Scene, kernel, patch, remap, smooth
from .objects import union
from .select import find, has


def circle_evidence(image):
    """Propose centers along edge normals. Check actual radial contrast all around each circle."""
    h, w = image.shape[:2]
    factor = 208 / max(h, w)
    src = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hh, ww = gray.shape
    side = min(hh, ww)
    if side < 70:
        return []
    lum = blur(gray, 0.86)
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    y, x = np.nonzero(mag > max(34, np.percentile(mag, 76)))
    if len(x) < 90:
        return []
    dx = gx[y, x] / mag[y, x]
    dy = gy[y, x] / mag[y, x]
    # Each point on a concentric pattern contributes even when a ring is interrupted.
    votes = np.zeros_like(gray)
    for r in range(round(side * 0.05), round(side * 0.48), 3):
        for radius in (-r, r):
            xs = np.rint(x + radius * dx).astype(np.int32)
            ys = np.rint(y + radius * dy).astype(np.int32)
            ok = (xs >= 0) & (xs < ww) & (ys >= 0) & (ys < hh)
            votes += np.bincount((ys * ww + xs)[ok], minlength=hh * ww).reshape(hh, ww)
    field = blur(votes, 2.2)
    peaks = field >= cv2.dilate(field, kernel(6))
    by, bx = np.nonzero(peaks)
    sel = np.argsort(-field[by, bx])[:7]
    candidates = [(float(bx[i]), float(by[i])) for i in sel]
    candidates.append(((ww - 1) / 2, (hh - 1) / 2))
    a = (np.arange(128) * tau / 128).astype(np.float32)
    results = []
    for cx, cy in candidates:
        limit = int(min(cx, cy, ww - 1 - cx, hh - 1 - cy))
        if limit < side * 0.09:
            continue
        radius = np.arange(limit, dtype=np.float32)[:, None]
        profile = cv2.remap(src, cx + np.cos(a) * radius, cy + np.sin(a) * radius, cv2.INTER_LINEAR).astype(
            np.float32
        )
        signed = profile[3:] - profile[:-3]
        avg = signed.mean(1)
        contrast = np.linalg.norm(avg, axis=1)
        channel = avg / np.maximum(1, contrast[:, None])
        directed = (signed * channel[:, None, :]).sum(2)
        frac = (directed > 20).mean(1)
        flat = contrast / np.maximum(1, np.mean(abs(directed), 1))
        strong = np.clip(contrast / 80, 0, 1) * frac * flat
        strong[radius[:-3, 0] < side * 0.071] = 0
        if not len(strong):
            continue
        rings = np.flatnonzero(
            (strong > 0.33)
            & (
                strong
                >= cv2.dilate(strong[:, None].astype("float32"), np.ones((5, 1), np.uint8)).ravel() - 1e-5
            )
        )
        if not len(rings):
            continue
        score = float(strong.max()) + 0.095 * min(len(rings), 8)
        rr = rings[strong[rings] > 0.43]
        best = int(rr[-1] if len(rr) else np.argmax(strong))
        results.append(
            (
                round(score, 3),
                round((cx + 0.5) / factor),
                round((cy + 0.5) / factor),
                round((best + 1.5) / factor),
                len(rings),
            )
        )
    return sorted(results, reverse=True)


def color_disk(image):
    """A single circular island of contrast may have very few luminance edges."""
    tone = np.median(image[::5, ::5], (0, 1))
    if np.ptp(tone) < 40:
        return None
    mask = (image.argmax(2) != tone.argmax()) & (np.ptp(image, 2) > 70)
    u = min(image.shape[:2]) / 640
    mask = cv2.morphologyEx(np.uint8(mask), cv2.MORPH_CLOSE, kernel(max(1, 3 * u)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    (x, y), r = cv2.minEnclosingCircle(contour)
    if r < 0.14 * min(image.shape[:2]) or min(x, y, image.shape[1] - x, image.shape[0] - y) < 1.035 * r:
        return None
    if cv2.contourArea(contour) < 0.85 * np.pi * r * r:
        return None
    return 1.0, round(x), round(y), round(r), 1


def crosses_rim(regions, circle):
    """A circular contour inside a drawing need not be an independent layer."""
    _, x, y, radius, _ = circle
    for item in regions:
        if item.quality < 0.63 or not 0.0005 < item.mask.mean() < 0.76:
            continue
        iy, ix = np.nonzero(item.mask)
        distance = np.hypot(iy - y, ix - x)
        if (distance < 0.98 * radius).mean() > 0.10 and (distance > 1.02 * radius).mean() > 0.10:
            return True
    return False


class WheelScene(Scene):
    """Rotate a round motif inside its printed outline and move reflection across the rim."""

    def __init__(self, s, strength, circle, regions=(), *, fixed=False):
        super().__init__(s.image, strength, "dial", s.guard)
        score, cx, cy, r, count = circle
        # A low-resolution student mask cannot certify that a single
        # circular boundary is free of intersecting foreground shapes.
        self.fixed = fixed or crosses_rim(regions, circle) or (getattr(s, "student", False) and count < 4)
        spin = not self.fixed and count >= 5 and r > 0.28 * min(self.h, self.w)
        clear = False
        if spin:
            # The radial score usually sees the last dark *centerline*. On flat
            # stock find the outermost ink too, or it will leave a stationary arc.
            paper = np.median(s.image[::6, ::6], (0, 1)).astype(np.float32)
            dist = np.hypot(self.x - cx, self.y - cy)
            colors = np.max(np.abs(s.image - paper), axis=2)
            surround = (dist > r * 1.055) & (dist < r * 1.11)
            if surround.any() and np.percentile(colors[surround], 96) < 32:
                rows, cols = np.nonzero((dist < r * 1.07) & (colors > 48))
                if len(rows) > 15:
                    (i, j), outer = cv2.minEnclosingCircle(np.column_stack((cols, rows)).astype(np.float32))
                    if 0.91 * r < outer < 1.09 * r:
                        r = round(outer + max(3, 4 * self.unit))
                        cx, cy = round(i + 0.5), round(j + 0.5)
                        clear = True
        self.cx, self.cy = cx - 0.5, cy - 0.5
        self.xf = self.x - self.cx
        self.yf = self.y - self.cy
        radius = np.hypot(self.xf, self.yf)
        self.ratio = radius / r
        self.phi = np.arctan2(self.yf, self.xf)
        self.mask = 1 - smooth(
            radius,
            r - (self.unit if clear else max(2, 0.027 * r)),
            r + max(1, 0.009 * r),
        )
        self.matte = (self.mask > 0.5).astype(np.uint8)
        if self.fixed:
            # The artwork stays still. Dimming only the printed strokes
            # avoids a static rectangular cutout in the reflected light.
            self.guard = 0.42 * print_strokes(s)
        self.control = self.mask * (1 - self.guard)
        self.spin = spin
        self.info = {
            "center": [cx, cy],
            "radius": r,
            "circular_score": score,
            "radial_features": count,
            "turn": self.spin,
        }
        self.pulse = tau * self.ratio * 1.6
        self.halo = np.exp(-((self.ratio - 1) ** 2) / 0.031)
        self.extra = {"ring": self.halo}
        if self.fixed:
            # Keep the geometry of intersecting layers intact. Move light only
            # on the visible face of the disk and the fine lines at its edge.
            self.name = "radial-light"
            self.matte = None
            for part in find(regions, "circle disk disc sun ring"):
                area = part.mask > 0
                if (
                    area.any()
                    and (self.ratio[area] < 1.04).mean() > 0.89
                    and (area[self.ratio < 1].mean() > 0.28)
                ):
                    self.control *= blur(part.mask.astype(np.float32), max(0.65, 1.5 * self.unit))
                    break
            self.control = np.maximum(self.control, 0.32 * self.halo)
            self.info["fixed_contour"] = True

    def draw(self, p, a):
        amp = self.strength
        if self.fixed:
            turn = self.phi - a - 0.38 * self.ratio
            spoke = (0.5 + 0.5 * np.cos(turn)) ** 10
            ripple = 0.5 + 0.5 * np.sin(self.pulse - 3 * a)
            gain = amp * self.control * smooth(self.ratio, 0, 0.12)
            rgb = self.image.astype(np.float32)
            rgb *= 1 - (gain * (0.05 + 0.14 * ripple) * (1 - spoke))[..., None]
            return rgb + (255 - rgb) * (gain * (0.45 * spoke + 0.07 * ripple))[..., None]
        # Continuous spin must complete an integer turn. Use a periodic arc at lower strengths.
        turn = a if self.spin and amp >= 0.8 else (0.56 * sin(a) - 0.07 * sin(2 * a)) * amp
        c, d = cos(turn), sin(turn)
        sx = self.cx + self.xf * c + self.yf * d
        sy = self.cy + self.yf * c - self.xf * d
        foreground = remap(self.image, sx, sy)
        grad = self.phi - 2 * a
        wave = 0.052 * np.cos(self.pulse - 2 * a)
        rim = 0.14 * np.maximum(np.cos(grad), 0) ** 8 * self.halo
        mask = self.mask[..., None]
        base = self.image.astype(np.float32)
        rgb = base + (foreground - base) * mask
        rgb += (255 - rgb) * (amp * rim)[..., None]
        rgb *= 1 + (amp * wave * self.mask)[..., None]
        return rgb


def dots(image):
    """Look for isolated, similarly sized daubs distributed on both axes."""
    h, w = image.shape[:2]
    unit = min(w, h) / 640
    foreground = abs(image - np.median(image[::5, ::5], (0, 1))).max(2)
    if np.percentile(foreground, 74) > 60:
        return None
    binary = np.uint8(foreground > max(48, np.percentile(foreground, 94) * 0.52))
    n, ids, stats, centers = cv2.connectedComponentsWithStats(binary)
    if n < 19:
        return None
    _left, _top, a, b, area = stats.T
    candidates = (
        (area >= 29 * unit * unit)
        & (area <= 1160 * unit * unit)
        & (a < 2.9 * b)
        & (b < 2.9 * a)
        & (area > 0.31 * a * b)
    )
    if candidates.sum() < 18:
        return None
    typical = float(np.median(area[candidates]))
    keep = candidates & (area > 0.31 * typical) & (area < 3.25 * typical)
    if keep.sum() < 18 or area[keep].sum() < binary.sum() * 0.56:
        return None
    mass = np.ptp(centers[keep], 0)
    if mass[0] < 0.32 * w or mass[1] < 0.27 * h:
        return None
    return ids, centers.astype(np.float32), keep


class DotsScene(Scene):
    """Small pools of ink catch the light in succession, at fixed positions."""

    def __init__(self, s, strength, evidence):
        super().__init__(s.image, strength, "light-grid", s.guard)
        ids, centers, keep = evidence
        u = self.unit
        x, y = centers.T
        x = x / self.w
        y = y / self.h
        distance = np.hypot(x - 0.5, y - 0.5)
        self.p1 = tau * (0.8 * x + 1.15 * y + 1.1 * distance)
        self.p2 = tau * (2.35 * distance - 0.43 * y)
        self.p3 = tau * (-1.4 * x + 0.25 * y)
        self.ids = ids
        self.keep = keep.astype(np.float32)
        self.control = self.keep[ids] * (1 - self.guard)
        self.fill = blur(self.image.astype(np.float32), max(1, 14 * u))
        self.residual = self.image - self.fill
        self.info["points"] = int(keep.sum())
        self.tint = (
            np.float32([0.61, 0.81, 1.0])
            if self.image[:, :, 2].mean() > self.image[:, :, 0].mean()
            else np.float32([1.0, 0.89, 0.74])
        )
        self.pale = 1 if np.median(self.image[::6, ::6]) < 127 else -1

    def draw(self, p, a):
        wave = 0.45 * np.cos(self.p1 - 2 * a) + 0.37 * np.sin(self.p2 - a) + 0.18 * np.cos(self.p3 - 3 * a)
        exposure = np.clip(0.52 + 0.76 * wave, 0, 1.2)
        gain = (exposure - 0.93) * self.keep
        out = self.image + self.residual * (gain[self.ids] * min(self.strength, 1.1))[..., None]
        emission = (np.clip(exposure - 0.47, 0, 1) ** 2 * self.keep)[self.ids]
        halo = blur(emission, max(1, 7 * self.unit))
        out += (self.pale * 92 * self.strength * halo)[..., None] * self.tint
        return out


def center(mask):
    y, x = np.nonzero(mask)
    if len(x) == 0:
        h, w = mask.shape
        return w * 0.5, h * 0.5
    return float(x.mean()), float(y.mean())


def edge_travel(mask, unit, default):
    """Map the closest outline sample to normalized arc length, avoiding a linear wipe."""
    h, w = mask.shape
    curves, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    paths = np.full(mask.shape, -1, np.float32)
    for curve in sorted(curves, key=len, reverse=True)[:128]:
        if len(curve) < max(12, 22 * unit):
            continue
        u, v = curve[:, 0, :].T
        lengths = np.hypot(np.diff(u, prepend=u[-1]), np.diff(v, prepend=v[-1]))
        phase = lengths.cumsum() / max(1, lengths.sum())
        paths[v, u] = phase + u.mean() / w + 0.25 * v.mean() / h
    if not (paths >= 0).any():
        return default
    dist, indices = cv2.distanceTransformWithLabels(
        np.uint8(paths < 0), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    visible = paths[paths >= 0][indices - 1] * tau
    return np.where(dist < max(3, 7 * unit), visible, default)


class EmitterScene(Scene):
    """Vary a visible source, its spill and nearby reflections without moving rigid edges."""

    def __init__(self, s, strength, region):
        rgb = s.image.astype(np.float32)
        neon = has(region, "neon sign")
        super().__init__(
            s.image,
            strength,
            "neon" if neon else "interior-light",
            np.zeros_like(s.guard) if neon else s.guard,
        )
        self.neon = neon
        self.orig = rgb
        self.control = region.mask.astype(np.float32)
        u = self.unit
        # On white paper a bright tube can have *less* saturation than its halo.
        # For a dark room, take only actual bright, colored pixels in the opening.
        value = rgb.max(2)
        color = np.ptp(rgb, 2)
        if neon:
            self.control = self.control * np.maximum(smooth(value, 234, 254), smooth(color, 16, 37))
        else:
            self.control = self.control * smooth(value, 101, 222) * smooth(color, 36, 100)
        self.carrier = blur(self.control, max(0.5, 1.25 * u))
        self.halo = blur(self.control, max(2, 9 * u))
        self.spill = blur(self.control, max(3, 37 * u))
        self.spill /= max(0.06, float(self.spill.max()))
        self.xp = tau * (self.x / self.w + 0.23 * self.y / self.h)
        self.extra["source"] = self.control
        self.info["parts"] = [region.label]
        if neon:
            # Soft reflected tint is confined to the floor below the emitter.
            x, y, w, h = cv2.boundingRect(region.mask)
            axis = (self.x - x) / w
            down = (self.y - y - h) / max(1, h)
            zone = smooth(down, -0.02, 0.025) * (1 - smooth(down, 0, 0.44))
            zone *= smooth(axis, -0.14, 0.0) * (1 - smooth(axis, 1, 1.14))
            border = self.control[max(0, y + h - round(10 * u)) : y + h, x : x + w]
            footprint = np.max(border, axis=0) if border.size else np.zeros(w, np.float32)
            contact = np.zeros(self.w, np.float32)
            contact[x : x + w] = footprint
            spill = cv2.GaussianBlur(contact[None], (0, 1), max(1, 9 * u))
            self.reflected = zone * (0.25 + 0.75 * smooth(color, 6, 34)) * spill
            self.narrow = region.mask.mean() < 0.13
            self.control = np.maximum(self.control, self.reflected)
            self.detail = rgb - blur(rgb, max(1, 4 * u))
            # Recover the light color from the halo. The tube itself may be white.
            colored = rgb[(self.carrier > 0.40) & (color > 14)]
            tone = np.median(colored, axis=0) if len(colored) else np.full(3, 220, np.float32)
            hue = (tone - tone.min()) / max(1, float(np.ptp(tone)))
            self.tint = (0.30 + 0.70 * hue).astype(np.float32)
            self.backlight = smooth(rgb.mean(2), 140, 236)
            self.tube = smooth(value, 233, 254) * smooth(rgb.min(2), 206, 239) * self.carrier
        else:
            self.tint = np.float32([1, 0.65, 0.22])
            self.control = np.maximum(self.control, self.spill * 0.47)

    def draw(self, p, a):
        # No channel can overshoot its available headroom, even at a white highlight.
        power = min(1.5, self.strength)
        arc = 0.50 + 0.34 * cos(2 * a + 0.23) + 0.16 * sin(3 * a)
        path = (0.5 + 0.5 * np.cos(self.xp - a)) ** 6
        if self.neon:
            pulse = arc * 0.72 + path * 0.28
            if self.narrow:
                gleam = 0.5 + 0.5 * np.cos(self.xp - a + 0.37 * np.sin(2 * a))
                glow = (self.spill * 0.39 + self.halo * 0.89) * (0.16 + gleam**8)
                peak = np.minimum(0.94, power * (glow + 0.42 * self.tube * pulse))
                lit = self.orig * (1 - (0.19 * power * (1 - pulse) * self.carrier)[..., None])
                return lit + (255 - lit) * self.tint * peak[..., None]
            # At the dim end of the cycle the acrylic and the paper are still visible.
            glow = 0.38 * self.spill + 0.59 * self.halo + self.reflected * 0.91
            tinted = self.tint - 1
            chroma = glow * pulse * power
            darken = power * (
                0.072 * self.spill + 0.165 * (1 - pulse) * self.carrier + 0.18 * (1 - pulse) * self.reflected
            )
            lit = self.orig * (1 - (darken * (0.42 + 0.58 * self.backlight))[..., None])
            lit *= 1 + tinted * (chroma * (1 - self.tube) * 0.48)[..., None]
            gleam = np.minimum(1.0, power * pulse * (0.79 * self.tube + 0.61 * glow))
            lit += (255 - lit) * self.tint * gleam[..., None]
            return lit + 0.35 * power * self.detail * self.spill[..., None]
        pulse = 0.70 * arc + 0.30 * path
        pulse = pulse * (0.82 + 0.18 * sin(5 * a))
        hot = np.clip(power * pulse * (0.55 * self.spill + 0.48 * self.halo), 0, 1)
        rgb = self.orig * (1 - (0.39 * power * (1 - pulse) * self.carrier)[..., None])
        return rgb + (255 - rgb) * self.tint * hot[..., None]


def light_source(s, parts, strength):
    for region in find(parts, "neon doorway window lamp bulb lantern"):
        if region.action not in ("glow", "flicker") or not 0.003 < region.mask.mean() < 0.57:
            continue
        if not has(region, "neon") and s.score("light", "glow", "fire", "window") < 0.19:
            continue
        light = EmitterScene(s, strength, region)
        if np.sum(light.carrier > 0.48) > s.image.shape[0] * s.image.shape[1] * 0.0007:
            return light
    return None


class SphereScene(Scene):
    """Relight a photographed orb behind the original type, including dark moon markings."""

    def __init__(self, s, strength, region):
        super().__init__(
            s.image,
            strength,
            "phase-light",
            s.guard * (1 - smooth(s.image.max(2).astype(np.float32), 15, 57)),
        )
        x, y, w, h = cv2.boundingRect(region.mask)
        self.rx = (self.x - x) * (2 / w) - 1
        self.ry = (self.y - y) * (2 / h) - 1
        d2 = self.rx**2 + self.ry**2
        self.rz = np.sqrt((1 - d2).clip(0, 1))
        self.control = region.mask * (1 - smooth(d2, 0.92, 1.03))
        self.orig = s.image.astype(np.float32)
        self.lit = self.control * smooth(self.orig.max(2), 8, 85)
        self.info["parts"] = [region.label]

    def draw(self, p, a):
        sun = 0.88 * sin(a) * self.rx - 0.26 * self.ry + (0.56 + 0.38 * cos(a)) * self.rz
        light = smooth(sun, -0.25, 0.85)
        shade = (light - 0.77) * self.lit * min(self.strength, 1.5)
        return self.orig + (0.71 * shade)[..., None] * self.orig


class Moonlight(Scene):
    """Light an existing crescent and its neighbours, without moving the artwork."""

    def __init__(self, s, strength, moon, stars):
        super().__init__(s.image, strength, "moonlight", s.guard)
        self.rgb = s.image.astype(np.float32)
        u = self.unit

        def haze(sigma):
            field = blur(moon.astype(np.float32), max(1, sigma * u))
            return field / max(0.012, float(field.max()))

        self.halo = (0.42 * haze(8) + 0.58 * haze(32)) * (1 - moon)
        self.spark = np.zeros_like(self.halo)
        self.phase = np.zeros_like(self.halo)
        # Restrict flashes to isolated pinpoints. Fine hatching inside the
        # principal figure should not look like clusters of new stars.
        rng = np.random.default_rng(331)
        for x, y in stars:
            r = max(3, round(11 * u))
            roi = np.s_[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
            d2 = (self.x[roi] - x) ** 2 + (self.y[roi] - y) ** 2
            power = np.exp(-d2 / max(1, 31 * u**2))
            self.phase[roi][power > self.spark[roi]] = rng.uniform(0, tau)
            np.maximum(self.spark[roi], power, out=self.spark[roi])
        self.info["points"] = len(stars)
        self.control = np.maximum(self.halo, self.spark)
        self.extra["source"] = moon

    def draw(self, p, a):
        phase = 0.5 + 0.5 * cos(a - 0.64)
        pulse = 0.05 + 0.32 * phase**1.7
        shine = (0.5 + 0.5 * np.cos(2 * a + self.phase)) ** 9
        gain = self.strength * (pulse * self.halo + 0.74 * shine * self.spark)
        return self.rgb + (255 - self.rgb) * np.minimum(1, gain)[..., None]


def moonlight(s, strength):
    if s.score("moon") < 0.5:
        return None
    h, w = s.image.shape[:2]
    u = min(h, w) / 640
    bright = np.uint8(s.image.min(2) > 175)
    if bright.mean() > 0.40:
        return None
    _, labels, stats, centers = cv2.connectedComponentsWithStats(bright)
    x, y, a, b, area = stats.T
    # The concave shape must be an isolated bright mark in the sky.
    candidate = (
        (y > 0.04 * h)
        & (y + b < 0.61 * h)
        & (x > 0.03 * w)
        & (x + a < 0.97 * w)
        & (a > 0.62 * b)
        & (a < 1.25 * b)
        & (b > 0.029 * h)
        & (b < 0.4 * h)
        & (area > 0.075 * a * b)
        & (area < 0.46 * a * b)
    )
    candidate[0] = False
    for i in np.argsort(-area * candidate):
        if not candidate[i]:
            break
        moon = np.uint8(labels == i)
        # In a crescent the bright pixels are on an arc. White lettering and
        # compact texture flecks normally occupy the centre of their disc.
        py, px = np.nonzero(moon)
        (cx, cy), radius = cv2.minEnclosingCircle(np.column_stack([px, py]).astype(np.float32))
        if (
            np.hypot(px.mean() - cx, py.mean() - cy) < 0.32 * radius
            or np.mean(np.hypot(px - cx, py - cy) < 0.5 * radius) > 0.04
        ):
            continue
        if s.guard[moon > 0].mean() > 0.10:
            continue
        ring = cv2.dilate(moon, kernel(max(2, 7 * u))) - moon
        if bright[ring > 0].mean() > 0.07:
            continue
        density = cv2.blur(bright.astype(np.float32), (max(3, round(22 * u)),) * 2)
        points = np.flatnonzero((area > 2 * u**2) & (area < 27 * u**2) & (a < 9 * u) & (b < 9 * u))
        stars = []
        for j in points:
            cx, cy = map(round, centers[j])
            if density[cy, cx] < 0.058 and not s.guard[cy, cx] and cy < 0.84 * h:
                stars.append((cx, cy))
        return Moonlight(s, strength, moon, stars[:180])
    return None


def starlight(s, strength, regions):
    """Prefer a luminous sky to ripple distortion on a dark planet or star field."""
    if s.score("space", "stars") < 0.82 or s.score("water", "sea", "lake") > 0.35:
        return None
    value = s.image.max(axis=2)
    mid, high = np.percentile(value[::3, ::3], [50, 99.7])
    if mid > 92 or high - mid < 30:
        return None
    sky = RadianceScene(s, strength, "starlight", regions)
    return sky if np.mean(sky.control > 0.12) >= 0.007 else None


class RadianceScene(Scene):
    """Evolving local light sources selected from existing pigment and contrast."""

    def __init__(self, s, strength, kind, parts, *, origin=None, travel=None):
        im = s.image
        super().__init__(im, strength, kind, np.zeros_like(s.guard))
        rgb = im.astype(np.float32)
        u = self.unit
        value = rgb.max(2)
        hue = rgb.max(2) - rgb.min(2)
        tone = np.median(rgb[::5, ::5], axis=(0, 1))
        ink = smooth(np.max(np.abs(rgb - tone), axis=2), 19, 103)
        self.tint = (
            np.float32([1.0, 0.92, 0.8])
            if rgb[:, :, 0].mean() > rgb[:, :, 2].mean()
            else np.float32([0.7, 0.86, 1.0])
        )
        self.base = blur(rgb, max(1.0, u * 13))
        self.sign = -1 if np.median(tone) > 151 else 1
        self.shape = (max(42, self.w // 3), max(42, self.h // 3))
        self.orig = rgb
        self.strokes = kind == "ink-light"
        if kind == "starlight":
            # A relative exposure keeps dim stars visible. Phases are shared
            # within each connected highlight, separate from the broad sweep.
            available = value[::3, ::3][s.guard[::3, ::3] < 0.15]
            mid, high = np.percentile(available if available.size else value, [50, 99.7])
            high = max(high, mid + 26)
            detail = value - blur(value, max(1.0, 2.4 * u))
            points = smooth(detail, 8, 44) * smooth(value, mid, high)
            field = smooth(value, mid + 0.08 * (high - mid), high)
            field = 0.8 * field + 0.90 * points + 0.45 * blur(points, max(1.0, 1.6 * u))
            self.path = tau * (0.91 * self.x / self.w + 0.31 * self.y / self.h)
            if s.score("stars") > 0.65:
                if s.peak("sky") > 0.60:
                    field *= smooth(s.field("sky"), 0.03, 0.42)
                field *= 1 - smooth(s.field("mountain"), 0.25, 0.65)
                count, ids = cv2.connectedComponents(np.uint8(detail > 5))
                phase = np.random.default_rng(156).uniform(0, tau, count).astype(np.float32)
                phase[0] = 0
                self.path += phase[ids]
            edge = np.minimum.reduce([self.x, self.w - 1 - self.x, self.y, self.h - 1 - self.y])
            self.guard = np.maximum.reduce([s.guard, print_strokes(s), 1 - smooth(edge, 2 * u, 16 * u)])
            self.control = np.clip(field, 0, 1)
            self.emission = field[..., None] * (rgb + 78)
            self.rim = tau * (1.4 * self.x / self.w + 0.64 * self.y / self.h)
            return
        if self.strokes:
            mask = (ink > 0.53).astype(np.uint8)
            # Thin, low-contrast geometry on a gradient can be less distant
            # from the median than an empty corner. Isolate the local strokes.
            shapes = [
                item
                for item in find(parts, "geometric star polygon diagram")
                if 0.02 < item.mask.mean() < 0.57
            ]
            # A vignette may be farther from the paper colour than the ink.
            corners = [
                a[: max(2, self.h // 10), : max(2, self.w // 10)].mean()
                for a in (mask, mask[::-1], mask[:, ::-1], mask[::-1, ::-1])
            ]
            vignette = min(corners) > 0.35 and mask.mean() < 0.28
            if vignette or (shapes or getattr(s, "student", False)) and s.score("line") > 0.40:
                support = cv2.dilate(union(shapes), kernel(5 * u)) if shapes else np.ones_like(mask)
                local = np.abs(rgb - blur(rgb, max(1, 2.4 * u))).max(2)
                thin = (local > 11).astype(np.uint8) & support
                if thin.mean() > 0.003 and thin.sum() < 0.42 * support.sum():
                    mask = cv2.dilate(thin, kernel(u))
                    self.info["local_strokes"] = True
            self.carrier = blur(mask.astype(np.float32), max(0.4, 0.75 * u))
            # A low-contrast embossing can be too faint for an absolute
            # threshold. Normalize only if real variation exists in the print.
            if not mask.any():
                variation = np.max(np.abs(rgb - tone), axis=2)
                limit = float(np.percentile(variation[::3, ::3], 97))
                if limit > 5:
                    local = smooth(variation, 0.22 * limit, limit)
                    self.carrier = 0.39 * local
                    mask = np.uint8(local > 0.4)
                    # High-contrast rectangles around very faint type are
                    # more noticeable than the ink. Fade light into them.
                    distance = cv2.distanceTransform(np.uint8(s.guard < 0.08), cv2.DIST_L2, 5)
                    self.guard = np.maximum(self.guard, 1 - smooth(distance, 0, max(3, 38 * u)))
                    self.info["relative_ink"] = True
            if vignette:
                self.carrier *= 0.59
            self.path = tau * (0.83 * self.x / self.w + 0.48 * self.y / self.h)
            self.rim = edge_travel(mask, u, self.path)
            self.info["contour"] = True
            self.control = self.carrier
            return
        # A small patch of color or bright sky can identify an emitter on dark paper.
        targets = find(
            parts,
            "orb moon beam ring nebula star burst glow planet light streak lamp diamond line",
        )
        bright = smooth(value, 72, 221)
        if kind == "street-lights" and np.count_nonzero(bright > 0.02) < 0.001 * value.size:
            # Recover lights that are still brighter than their surroundings
            # in a low-key picture, without amplifying a uniform black plate.
            mid, dim, high = np.percentile(value[::2, ::2], [50, 90, 99.95]).tolist()
            if high > mid + 18:
                bright = 1.85 * smooth(value, max(mid + 8, dim), max(high, dim + 12))
                self.info["dark_lights"] = True
        saturation = smooth(hue, 22, 99)
        self.control = bright * (0.58 + 0.42 * saturation)
        if targets:
            paint = union(targets)
            self.control *= 0.58 + 0.42 * blur(paint.astype(np.float32), max(1, 4 * u))
        if kind == "street-lights":
            self.guard = print_strokes(s)
            self.control *= 0.51 + 0.49 * s.color
            self.control *= 1 - 0.86 * smooth(s.field("face"), 0.25, 0.54)
        elif kind == "orbit-light":
            self.guard = s.guard
        else:
            accent = smooth(abs(rgb - self.base).max(2), 7, 58)
            self.control = ink * (0.40 + 0.60 * accent)
            edge = np.minimum(self.y, self.h - 1 - self.y)
            self.control *= smooth(edge, 0.024 * self.h, 0.105 * self.h)
            self.guard = blur(s.guard.copy(), max(1, 5 * u))
        main = [r for r in targets if 0.025 < r.mask.mean() < 0.59]
        cx, cy = (
            origin
            if origin is not None
            else center(main[0].mask if main and kind == "orbit-light" else self.control > 0.35)
        )
        rx, ry = self.x - cx, self.y - cy
        radius = np.hypot(rx, ry)
        distance = radius / min(self.h, self.w)
        self.path = np.arctan2(ry, rx)
        if kind == "street-lights":
            # Each group of neighboring luminous surfaces has its own rhythm.
            labels = cv2.connectedComponents(cv2.dilate(np.uint8(self.control > 0.18), kernel(5 * u)))[1]
            rng = np.random.default_rng(148)
            p = rng.uniform(0, tau, int(labels.max()) + 1).astype(np.float32)
            self.path = p[labels] + 0.26 * self.y / self.h
        if kind == "radiating":
            self.path = tau * (distance * 2.62 + 0.09 * np.cos(3 * self.path))
        if travel:
            # Move highlights along an existing trail. The outer silhouette
            # and individual fragments keep their original shape.
            tx, ty = travel[0] - cx, travel[1] - cy
            length = max(1, float(np.hypot(tx, ty)))
            along = (tx * rx + ty * ry) / (length * length)
            offset = (ty * rx - tx * ry) / (length * length)
            self.path = tau * (along + 0.33 * offset**2)
            self.control *= np.exp(-1.23 * offset**2) * smooth(along, -0.51, 0.05)
            self.info["destination"] = [round(float(x)) for x in travel]
        self.rim = tau * (1.4 * distance + 0.19 * self.y / self.h)
        self.emission = self.control[..., None] * (rgb + 38)
        self.info.update(center=[round(cx), round(cy)])

    def glow(self, amount, sigma):
        small = cv2.resize(amount, self.shape, interpolation=cv2.INTER_AREA)
        return patch((self.w, self.h), blur(small, max(0.65, sigma * self.unit / 3)))

    def draw(self, p, a):
        power = self.strength
        if self.strokes:
            sweep = (0.5 + 0.5 * np.cos(self.path - a)) ** 4
            trace = (0.5 + 0.5 * np.cos(self.rim - 2 * a)) ** 10
            gleam = 0.62 * sweep + 0.76 * trace
            shade = (gleam * 0.44 - 0.245) * self.carrier
            luminous = self.glow(gleam * self.carrier, 7)
            around = self.glow(gleam * self.carrier, 19)
            rgb = self.orig + power * shade[..., None] * (self.orig - self.base)
            if self.sign == 1:
                rgb += (255 - rgb) * power * ((0.42 * luminous + 0.35 * around)[..., None] * self.tint)
            else:
                rgb *= 1 - power * (0.21 * luminous + 0.17 * around)[..., None]
            return rgb
        if self.name == "street-lights":
            gain = (
                0.6 * np.cos(self.path + 2 * a)
                + 0.27 * np.sin(self.path * 3 - 3 * a)
                + 0.13 * np.sin(7 * a + self.path)
            )
            gain = 0.46 * gain + 0.12
        elif self.name == "streak":
            gain = 1.34 * (0.5 + 0.5 * np.cos(self.path - 2 * a)) ** 6 - 0.15
        elif self.name == "radiating":
            gain = 0.72 * (0.5 + 0.5 * np.cos(self.path - 3 * a)) ** 3 - 0.27
        else:
            gain = (
                1.17 * (0.5 + 0.5 * np.cos(self.path - a)) ** 13
                + 0.57 * (0.5 + 0.5 * np.cos(2 * self.path + 3 * a - self.rim)) ** 11
                - 0.16
            )
        signal = self.emission * gain[..., None]
        halo = self.glow(signal, 10)
        core = self.glow(signal, 3)
        # Compress specular highlights before clipping so a luminous stroke
        # retains its texture and never turns into a featureless white patch.
        delta = power * (0.68 * signal + 0.67 * halo + 0.28 * core)
        room = 266 - self.orig
        return self.orig + delta * room / (room + np.maximum(0.0, 0.94 * delta))
