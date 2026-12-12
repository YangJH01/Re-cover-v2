"""Recover a pigmented sheet with long strands and animate necking, release and recoil."""

from dataclasses import dataclass
from math import tau

import cv2
import numpy as np

from .core import Scene, biggest, kernel, remap, smooth, split_layer


@dataclass
class Strand:
    x: float
    length: int
    radius: float
    centers: np.ndarray
    radii: np.ndarray
    pigment: np.ndarray
    release: float | None = None
    texture: np.ndarray | None = None


def recover_strokes(image, first, *, preserve_gaps=False):
    """Extend the semantic segment along strokes of the same dominant hue."""
    size = min(first.shape)
    inside = cv2.erode(first, kernel(size * 0.004)) > 0
    if inside.sum() < size * size * 0.01:
        return None
    palette = np.median(image[inside], axis=0)
    hi = int(palette.argmax())
    lo = int(palette.argmin())
    if palette[hi] - palette[lo] < 30:
        return None
    contrast = image[:, :, hi].astype(np.float32) - image[:, :, lo]
    hue = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 0]
    mode = int(np.bincount(hue[inside & (contrast > 28)], minlength=180).argmax())
    gap = np.abs((hue.astype(np.float32) - mode + 90) % 180 - 90)
    near = (contrast > 18) & (gap < 13) & (image[:, :, hi] > 42)
    line = cv2.morphologyEx(
        near.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((max(3, round(size * 0.014)), 1), np.uint8),
    )
    line = cv2.morphologyEx(line, cv2.MORPH_OPEN, np.ones((max(5, round(size * 0.025)), 1), np.uint8))
    mask = biggest(near | (first > 0) | (line > 0))
    if not preserve_gaps:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel(max(1, size * 0.002)))
    if not 0.72 * first.sum() < mask.sum() < 1.4 * first.sum():
        return None
    return mask


def strands(image, mask, *, short=False):
    """Estimate a common attachment line from the thick body, then trace thin components."""
    size = min(mask.shape)
    body = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel(max(2, size * 0.025)))
    _, top, width, height = cv2.boundingRect(body)
    root = top + height + round(0.011 * size)
    if height < 0.1 * size or width < 0.14 * size or root > 0.89 * mask.shape[0]:
        return root, []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask[root:])
    parts = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if y != 0 or h < size * 0.052 or w > width * 0.12 or h < (1.85 if short else 3) * w or area / h < 2:
            continue
        a = labels[:h, x : x + w] == index
        count_by_row = a.sum(axis=1)
        cx = x + (a @ np.arange(w, dtype=np.float32)) / np.maximum(1, count_by_row)
        center = float(np.median(cx))
        if np.ptp(cx) > max(2 * w, 0.035 * size):
            continue
        yr, xr = np.nonzero(a)
        inner = np.abs(xr + x - cx[yr]) < np.maximum(1.1, count_by_row[yr] * 0.3)
        pigment = np.median(image[root + yr[inner], x + xr[inner]], axis=0).astype(np.float32)
        r = float(np.median(count_by_row) * 0.5)
        # The tip is reconstructed from the local pigment and its own width.
        profile = cv2.GaussianBlur(
            count_by_row.astype(np.float32)[:, None] * 0.5,
            (1, 0),
            max(0.8, size * 0.004),
        ).ravel()
        path = cv2.GaussianBlur(cx.astype(np.float32)[:, None], (1, 0), max(1, size * 0.008)).ravel()
        stroke = Strand(center, h, r, path, profile, pigment)
        if short and r >= 3:
            # Trace highlights already painted into the strand. Store each
            # row in normalised cross-section coordinates so its original
            # pigment follows stretching and contraction of the liquid.
            pixels = image[root : root + h, x : x + w].copy()
            pixels[~a] = np.uint8(pigment)
            axis = np.linspace(-1, 1, 33, dtype=np.float32)
            sample_x = (cx - x)[:, None] + 0.5 * (count_by_row[:, None] - 1) * axis
            sample_y = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], sample_x.shape)
            stroke.texture = remap(pixels, sample_x, sample_y)
        parts.append(stroke)
    parts.sort(key=lambda a: a.x)
    return root, parts


def prepare_ink(image, first, *, thin=False):
    if first is None:
        return None
    mask = recover_strokes(image, first, preserve_gaps=thin)
    plain = mask is None
    if plain:
        # A grey stroke on saturated paper has no hue to extend. Its own
        # contour needs three attached tips to avoid cutting a letter.
        if not thin or not 0.03 < first.mean() < 0.50:
            return None
        values = image[first > 0]
        if np.mean(np.ptp(values, axis=1) < 38) < 0.90:
            return None
        mask = first
    root, parts = strands(image, mask, short=plain)
    if len(parts) < (2 if thin and not plain else 3):
        return None
    active = [
        s
        for s in parts
        if s.radius >= min(mask.shape) * (0.0019 if thin else 0.003) and s.length > 0.085 * min(mask.shape)
    ]
    if len(active) < 2:
        return None
    active.sort(key=lambda s: s.radius * s.length * float(s.pigment.max()), reverse=True)
    selected = active[:4]
    for i, s in enumerate(selected):
        s.release = (0.13 + i / len(selected) + 0.032 * np.sin(i * 6.8)) % 1.0
    return mask, root, parts


def _restore_tips(image, matte, root, parts, unit, background):
    """Quilt small pieces of real background under strands that retract or leave."""
    h, w = matte.shape
    margin = max(3, int(6 * unit))
    step = max(14, int(32 * unit))
    missing = cv2.dilate(matte, kernel(max(1, unit)))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blocks = cv2.integral(missing)
    for part in parts:
        if part.length < step:
            continue
        radius = round(part.radius * 1.66) + margin
        left, right = round(part.x) - radius, round(part.x) + radius
        if left < 0 or right > w:
            continue
        for top in range(root + margin, min(h - step, root + part.length + margin), step):
            bottom = min(h, top + step)
            roi = (slice(top, bottom), slice(left, right))
            sy, ey = max(0, top - step // 2), min(h, bottom + step // 2)
            xl, xr = max(0, left - 5 * step), min(w, right + 5 * step)
            ref = gray[roi]
            shape = (bottom - top, right - left)
            holes = missing[roi]
            known = (1 - holes).astype(np.uint8)
            if known.sum() < ref.size * 0.2:
                continue
            costs = cv2.matchTemplate(gray[sy:ey, xl:xr], ref, cv2.TM_SQDIFF, mask=known)
            dy, dx = shape
            area = blocks[sy : ey + 1, xl : xr + 1]
            blocked = area[dy:, dx:] - area[dy:, :-dx] - area[:-dy, dx:] + area[:-dy, :-dx]
            costs[blocked > 0] = np.inf
            if not np.isfinite(costs).any():
                continue
            _, _, (x, y), _ = cv2.minMaxLoc(costs)
            tex = image[y + sy : y + sy + dy, x + xl : x + xl + dx]
            a = holes > 0
            background[roi][a] = tex[a]


class InkScene(Scene):
    def __init__(self, image, strength, guard, shape):
        super().__init__(image, strength, "viscous-fabric", guard)
        self.matte, self.root, self.parts = shape
        self.cutout = self.matte
        self.plate, self.rgba = split_layer(image, self.matte, self.unit)
        _restore_tips(image, self.matte, self.root, self.parts, self.unit, self.plate)
        x0, y0, w, _h = cv2.boundingRect(self.matte)
        span = self.root - y0
        self.left = x0
        self.span = w
        self.bounds = (
            slice(max(0, y0 - round(0.045 * self.h)), self.h),
            slice(
                max(0, x0 - round(0.05 * self.w)),
                min(self.w, x0 + w + round(0.05 * self.w)),
            ),
        )
        self.control = self.matte * smooth((self.x - x0) / w, -0.45, 1)
        self.control[self.root :] = self.matte[self.root :]
        self.info = {
            "strands": len(self.parts),
            "root": self.root,
            "release": [[round(s.x, 2), round(s.release, 5)] for s in self.parts if s.release is not None],
        }
        y = self.y[self.bounds]
        u = (self.x[self.bounds] - x0) / w
        v = (y - y0) / max(1, span)
        self.lag = np.clip(v - 1, 0, 1.15)
        self.envelope = (0.16 + 0.86 * smooth(u, -0.1, 1)) * (1 - 0.75 * smooth(v, 0.72, 1.56))
        self.wave = tau * (u * 1.21 + 0.14 * v) + 1.3 * self.lag
        self.harmonic = tau * (u * 2.04 - 0.26 * v)
        self.breath = tau * (0.53 * u + 0.19 * v)
        self.plain = np.arange(1 + self.h - self.root, dtype=np.float32)
        self.billow = None

    def _filament(self, s, sy, sx, phase, angle):
        height = s.length
        unit = self.unit
        amp = self.strength
        if s.release is None or amp < 0.15:
            elapsed = 0.0
            narrow = 0.0
            end = 1.0
            length = height * (1 + amp * 0.105 * np.sin(angle + (s.x - self.left) / self.span * tau))
            split = 0.75
            peak = height
        else:
            elapsed = (phase - s.release) % 1.0
            split = 0.76
            peak = height + min(height * 0.28, unit * 28) * min(amp, 1.45)
            recoil = smooth(elapsed, 0, 0.09)
            # Creep slowly before letting gravity pull the bulb down. A zero
            # slope at the end makes the bulb appear to hang after separation.
            growth = 0.56 * smooth(elapsed, 0.08, 1) + 0.44 * (max(0.0, elapsed - 0.76) / 0.24) ** 2
            length = peak * (split + (1 - split) * growth) - height * 0.125 * min(amp, 1.3) * np.sin(
                np.pi * recoil
            )
            end = split + (1 - split) * recoil
            narrow = 1 - recoil + smooth(elapsed, 0.72, 1.0) * (0.70 + 0.30 * smooth(elapsed, 0.953, 1))
        # Coordinates in the pigment at the time of release. Parent and free tip
        # share the same neck profile at that instant.
        y = sy - self.root
        v = y / length
        coord = v * end
        dangling = np.zeros(v.shape, bool)
        shrink = 1.0
        if s.release is not None and elapsed < 0.22 and amp >= 0.15:
            age = elapsed * 6.0
            # As the neck breaks, estimate a free drop from the volume of
            # the end of a cylindrical strand. A thick short tip rounds out,
            # a long thin one contracts. Do not squash all tips by half.
            fallen = (1 - split) * peak
            drop_radius = (0.68 * s.radius**2 * fallen) ** (1 / 3)
            tension = smooth(age, 0.015, 0.24)
            shrink = 1 + tension * (2.17 * drop_radius / fallen - 1)
            bottom = peak + unit * (52 * age + 345 * age**2) + 0.5 * fallen * (shrink - 1)
            free = 1 + (y - bottom) / (peak * shrink)
            dangling = (v > 1) & (free >= split) & (free < 1.01)
            coord = np.where(dangling, free, coord)
        # Recover an individual curved centerline and width from each cross-section.
        profile = self.plain[: len(s.centers)]
        row = coord.clip(0, 1) * (len(profile) - 1)
        center = np.interp(row, profile, s.centers).astype(np.float32)
        width = np.interp(row, profile, s.radii).astype(np.float32)
        extent = np.clip(coord, 0, 1)
        weight = smooth(extent, 0.12, 0.7)
        width = width * (1 - 0.60 * weight) + s.radius * 0.60 * weight
        tip = smooth(extent, 0.81, 0.96)
        accumulation = (
            1 - smooth(elapsed, 0, 0.10) + smooth(elapsed, 0.47, 0.97) if s.release is not None else 0.48
        )
        width *= 1 + (0.22 + 0.30 * accumulation) * tip - 0.10 * smooth(extent, 0.1, 0.42)
        center += (
            unit
            * amp
            * (
                1.52 * np.sin(2 * angle + 4.7 * s.x / self.span - 1.4 * extent)
                + 0.74 * np.cos(angle + 4 * extent)
            )
            * weight
        )
        width *= 1 - narrow * 0.997 * np.exp(-(((coord - split) / 0.083) ** 2))
        # Round the liquid cap and let the two free surfaces go to zero at separation.
        dist = np.where(dangling, (1 - coord) * peak * shrink, (1 - v) * length)
        cap = np.clip(dist / np.maximum(s.radius * 1.36, 1.0), 0, 1)
        width *= np.sqrt(cap * (2 - cap))
        if dangling.any():
            q = (coord[dangling] - split) / (1 - split)
            dome = np.sqrt(np.clip(4 * q * (1 - q), 0, 1))
            width[dangling] += tension * (drop_radius * dome - width[dangling])
        radial = np.abs(sx - center)
        alpha = smooth(width - radial, -0.53, 0.53) * smooth(dist, -0.5, 0.6)
        alpha *= smooth(width, 0.0, 0.50)
        shade = 1 - 0.68 * smooth(radial - width, -1.14 * unit, -0.1 * unit)
        shine = 0.11 * np.exp(-(((sx - center + 0.38 * width) / np.maximum(0.14 * width, 0.42)) ** 2)) * tip
        if s.texture is not None:
            u = 0.5 + 0.5 * ((sx - center) / np.maximum(0.5, width)).clip(-1, 1)
            tone = remap(s.texture, u * (s.texture.shape[1] - 1), row)
            rgb = tone * (alpha * (0.88 + 0.12 * shade))[..., None]
        else:
            rgb = (s.pigment[None, None, :] * (shade + shine)[..., None]) * alpha[..., None]
        return np.dstack((rgb, alpha)), smooth(y, 0, min(18 * unit, height * 0.28))

    def draw(self, p, angle):
        region = self.bounds
        x, y = self.x[region], self.y[region]
        q = self.wave - 2 * angle
        force = self.envelope * self.strength
        dy = (
            self.unit
            * force
            * (13.5 * np.sin(q) + 3.5 * np.sin(self.harmonic - 3 * angle) + 5.5 * np.sin(self.breath - angle))
        )
        dx = (
            self.unit
            * force
            * (4.2 * np.cos(q) + 2.4 * np.cos(self.harmonic - angle) + 1.8 * np.sin(self.breath - 2 * angle))
        )
        if self.billow is not None:
            # As a ridge turns towards the viewer, the projected cloth
            # compresses horizontally and the free edge lifts.
            lift = self.billow * force
            dx += self.unit * lift * (5.4 * np.sin(q - 0.62) + 3.7 * np.sin(self.breath - angle))
            dy += self.unit * lift * (3.9 * np.cos(self.breath - angle) + 2.2 * np.sin(q + 0.43))
        sx, sy = x - dx, y - dy
        fg = remap(self.rgba, sx, sy, clear=True)
        offset = region[1].start
        for i, s in enumerate(self.parts):
            pad = max(4, round(3.3 * s.radius + 2 * self.unit))
            lo, hi = s.x - pad, s.x + pad
            if i:
                lo = max(lo, (s.x + self.parts[i - 1].x) * 0.5)
            if i + 1 < len(self.parts):
                hi = min(hi, (s.x + self.parts[i + 1].x) * 0.5)
            left = max(0, round(lo) - offset)
            right = min(x.shape[1], round(hi) - offset)
            if right <= left:
                continue
            r = (slice(self.root - region[0].start - 1, None), slice(left, right))
            filament, blend = self._filament(s, sy[r], sx[r], p, angle)
            fg[r] += (filament - fg[r]) * blend[..., None] * smooth(self.strength, 0.08, 0.42)
        normal = 0.090 * np.cos(q) + 0.035 * np.cos(self.harmonic - 3 * angle)
        if self.billow is not None:
            normal += self.billow * (0.075 * np.sin(q + 0.61) + 0.032 * np.cos(2 * q))
        fg[:, :, :3] *= (1 + force * normal * (1 - 0.76 * smooth(self.lag, 0, 0.2)))[..., None]
        result = self.image.astype(np.float32)
        result[region] = self.plate[region] * (1 - fg[:, :, 3:]) + fg[:, :, :3]
        return result
