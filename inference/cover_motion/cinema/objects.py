"""A supported limb, hinged wing, swimmer or suspended group on a restored plate."""

from math import cos, sin

import cv2
import numpy as np

from ..studio.core import Scene, kernel, remap, smooth
from ..studio.shapes import paper_guard
from .matting import matte, narrow_part


def union(regions):
    return np.maximum.reduce([r.mask for r in regions])


def clean(mask, u):
    # Remove isolated pixels, keeping slender attached stems and thread.
    count, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return mask
    keep = stats[:, 4] >= max(2, round(4 * u * u))
    keep[0] = False
    return cv2.morphologyEx(keep[ids].astype(np.uint8), cv2.MORPH_CLOSE, kernel(max(1, u)))


def frame_of(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return float(x), float(y), float(w), float(h)


def rotate(x, y, cx, cy, theta):
    """Rotate sampling coordinates around a fixed or moving joint."""
    a, b = cos(theta), sin(theta)
    return cx + a * (x - cx) + b * (y - cy), cy - b * (x - cx) + a * (y - cy)


def sample(fg, x, y):
    return remap(fg, x, y, clear=True)


def over(bg, rgba):
    return bg * (1 - rgba[..., 3:]) + rgba[:, :, :3]


def folded_span(body, wing):
    """A narrow hinge has a short contact line relative to the span of the wing."""
    if not body.any() or not wing.any():
        return False
    y, x = np.nonzero(wing)
    depth = cv2.distanceTransform(1 - body, cv2.DIST_L2, 5)[y, x]
    edge = depth <= max(1.4, float(np.percentile(depth, 5)))
    r = np.hypot(x - np.median(x[edge]), y - np.median(y[edge]))
    return np.percentile(r[edge], 90) > 0.44 * max(1, r.max())


class FoldedWing(Scene):
    """Bend the feather field inside its outline. No body pixels are available underneath."""

    def __init__(self, s, strength, wing):
        super().__init__(s.image, strength, "folded-wing", s.guard)
        x, y, w, h = cv2.boundingRect(wing)
        self.bounds = (slice(y, y + h), slice(x, x + w))
        area = wing[self.bounds]
        depth = cv2.distanceTransform(np.pad(area, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        pts = cv2.findNonZero(area)
        ax, ay, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        if ay < 0:
            ax, ay = -ax, -ay
        self.axis = (ax, ay)
        self.xx, self.yy = self.x[self.bounds], self.y[self.bounds]
        position = ax * (self.xx - x - x0) + ay * (self.yy - y - y0)
        span = np.ptp(position[area > 0])
        self.reach = (position - position[area > 0].min()) / max(1.0, span)
        support = smooth(depth, 0.0, max(2.0, 13 * self.unit))
        self.illumination = None
        self.bend = support * np.minimum(0.19 * depth, 0.034 * span)
        self.bend *= 0.48 + 0.52 * self.reach
        self.control[self.bounds] = self.bend / max(1.0, self.bend.max())
        self.surface = self.control
        self.extra["flight_surface"] = self.surface
        self.info = {"parts": ["bird", "wing"], "attachment": "broad"}

    def draw(self, p, a):
        ax, ay = self.axis
        along = 2 * a - 1.9 * self.reach
        sweep = self.strength * self.bend * (np.sin(along) + 0.24 * np.cos(3 * a - 3.8 * self.reach))
        lift = self.strength * self.bend * 0.34 * np.cos(along)
        result = (
            self.illumination.draw(p, a) if self.illumination is not None else self.image.astype(np.float32)
        )
        feather = remap(result, self.xx + ay * sweep - ax * lift, self.yy - ax * sweep - ay * lift)
        shade = 0.095 * self.strength * self.surface[self.bounds] * np.cos(along + 0.2)
        result[self.bounds] = feather * (1 + shade[..., None])
        return result


def trace_tips(image, mask, u):
    # A thin tip may extend past the semantic proposal. Follow the local
    # luminance contrast only where it is connected to this silhouette.
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    x, _, w, _ = cv2.boundingRect(mask)
    axis = np.arange(mask.shape[1])
    ends = np.abs(axis - (x + w / 2)) > 0.22 * w
    inset = mask[:, ends]
    rim = cv2.dilate(mask, kernel(8 * u)) - cv2.dilate(mask, kernel(4 * u))
    if not inset.any() or not rim[:, ends].any():
        return mask
    base = np.median(gray[:, ends][inset > 0])
    background = np.median(gray[:, ends][rim[:, ends] > 0])
    if abs(background - base) < 42:
        return mask
    zone = cv2.dilate(mask, kernel(max(3, 0.093 * w)))
    threshold = background + 0.23 * (base - background)
    ink = gray < threshold if base < background else gray > threshold
    tips = np.uint8(ink & (zone > 0) & ends[None, :])
    _, ids = cv2.connectedComponents(tips)
    contact = np.bincount(ids[mask > 0])
    attach = np.flatnonzero(contact > max(2, 4 * u * u))
    return np.maximum(mask, np.uint8(np.isin(ids, attach[attach > 0])))


def sky_plate(image, mask, margin):
    # Diffuse the cloud colours across a slender gap. Copying the nearest
    # colour leaves a visible seam where the two sides of the gap meet.
    hole = cv2.dilate(mask, kernel(max(1, margin - 1)))
    return cv2.inpaint(image, hole, max(2, 0.67 * margin), cv2.INPAINT_NS).astype(np.float32)


class ObjectScene(Scene):
    def __init__(self, s, strength, kind, parts, fill, *, wing=None):
        super().__init__(s.image, strength, kind, s.guard)
        u = self.unit
        mask = clean(union(parts), u)
        if kind == "pendulum":
            mask = narrow_part(self.image, mask)
        if wing is not None:
            _, _, width, height = cv2.boundingRect(mask)
            if width > 3.1 * height:
                mask = trace_tips(self.image, mask, u)
                if getattr(fill, "path", None) is None:
                    fill = sky_plate
        self.matte = mask
        self.cutout = mask
        self.plate, self.rgba = matte(self.image, mask, fill)
        self.x0, self.y0, self.bw, self.bh = frame_of(mask)
        y, x = np.nonzero(mask)
        self.cx, self.cy = float(x.mean()), float(y.mean())
        self.span = max(8, self.bw, self.bh)
        self.control = self.rgba[:, :, 3].copy()
        self.attached = kind in ("pendulum", "stem", "palm", "perched")
        if kind in ("buoyant", "suspended-object", "hover", "swim"):
            self.guard = s.guard * (1 - cv2.dilate(mask, kernel(max(3, 5 * u))))
        # Strength is affected by the learned motion tendency; the joint geometry stays fixed.
        weight = s.motion[mask > 0].mean()
        self.gain = float(0.82 + 0.38 * weight)
        self.info = {
            "parts": [r.label for r in parts],
            "anchor": [round(self.cx, 1), round(self.cy, 1)],
        }
        pad = round(min(self.h, self.w) * 0.17)
        self.bounds = (
            slice(max(0, int(self.y0) - pad), min(self.h, int(self.y0 + self.bh) + pad)),
            slice(max(0, int(self.x0) - pad), min(self.w, int(self.x0 + self.bw) + pad)),
        )
        if kind in ("stem", "palm"):
            self.guard = paper_guard(s)
        self.wing = None
        self.type_clearance = 1.0
        self.pinned = 1.0
        self.paired = wing is not None and self.spread_wings(wing.mask)
        if wing is not None and not self.paired:
            self.install_wing(wing.mask)
        if self.attached:
            self.socket(mask)
            if kind == "stem":
                edge = np.minimum(self.y, self.h - 1 - self.y)
                self.type_clearance = smooth(edge[self.bounds], 0.042 * self.h, 0.195 * self.h)

    def socket(self, mask):
        u = self.unit
        x, y, w, h = self.x0, self.y0, self.bw, self.bh
        xs = self.x[self.bounds]
        ys = self.y[self.bounds]
        if self.name == "perched":
            # Pivot at the support under the chest, not the lowest tail feather.
            self.pivot = (self.cx, y + 0.65 * h)
            self.axis = (0, -1)
            self.along = np.clip((self.pivot[1] - ys) / max(1, 0.65 * h), 0, 1)
        elif self.name == "pendulum":
            # Narrow dangling shapes are suspended from the top.
            self.pivot = (self.cx, y + 0.035 * h)
            self.along = np.clip((ys - y) / h, 0, 1)
            self.axis = (0.0, 1.0)
        else:
            rim = [
                mask[: max(1, round(4 * u))].sum(),
                mask[max(0, self.h - round(4 * u)) :].sum(),
                mask[:, : max(1, round(4 * u))].sum(),
                mask[:, max(0, self.w - round(4 * u)) :].sum(),
            ]
            candidates = [
                (self.cx, y),
                (self.cx, y + h),
                (x, self.cy),
                (x + w, self.cy),
            ]
            normals = [(0, 1), (0, -1), (1, 0), (-1, 0)]
            # A plant can be cropped by the border of an inset illustration.
            # Keep straight cut edges pinned even if they are inside the sleeve.
            if self.name == "stem":
                i, j, a, b = cv2.boundingRect(mask)
                region = mask[j : j + b, i : i + a]
                edge = max(1, round(3 * u))
                contact = [
                    region[:edge].mean(),
                    region[-edge:].mean(),
                    region[:, :edge].mean(),
                    region[:, -edge:].mean(),
                ]
                gaps = (ys - y, y + h - ys, xs - x, x + w - xs)
                for k, v in enumerate(contact):
                    if v > 0.45:
                        rim[k] = v * max(w, h) * edge
                        self.pinned = self.pinned * smooth(gaps[k], 1.8 * u, 0.26 * min(w, h))
            side = (
                int(np.argmax(rim))
                if max(rim) > 0
                else (1 if self.cy > self.h / 2 or self.name == "stem" else 0)
            )
            self.axis = normals[side]
            self.pivot = candidates[side]
            ax, ay = self.axis
            length = h if ay else w
            self.along = np.clip(((xs - self.pivot[0]) * ax + (ys - self.pivot[1]) * ay) / length, 0, 1)
        self.free = smooth(self.along, 0.045, 1.03)
        self.info["anchor"] = [round(v, 1) for v in self.pivot]

    def spread_wings(self, mask):
        """A frontal silhouette has two tapering spans and a thick central root."""
        if self.bw < 3.1 * self.bh or self.bw < 45:
            return False
        center = self.x0 + 0.5 * self.bw
        if abs(self.cx - center) > 0.13 * self.bw:
            return False
        columns = self.matte.sum(0)[int(self.x0) : int(self.x0 + self.bw)]
        left, _, body, _, right = [np.mean(group) for group in np.array_split(columns, 5)]
        if min(left, right) < 0.2 * body or max(left, right) > 0.86 * body:
            return False
        tip = np.nonzero(mask)[1]
        if not tip.size or abs(tip.mean() - center) < 0.12 * self.bw:
            return False
        # The network may indicate just the nearer wing. Both tips share a
        # stroke but neither the centre nor the object it supports may drift.
        self.jx = center
        self.info["attachment"] = "paired"
        self.info["wing_joint"] = [round(center, 2), round(self.cy, 2)]
        self.reach = np.clip(abs(self.x[self.bounds] - center) / (0.5 * self.bw), 0, 1)
        self.extra["flight_surface"] = self.control * smooth(abs(self.x - center) / self.bw, 0.10, 0.47)
        return True

    def glide(self, angle, v):
        region = self.bounds
        x, y = self.x[region], self.y[region]
        phase = 4 * angle - 0.82 * self.reach
        beat = np.sin(phase) - 0.19 * np.cos(2 * phase)
        span = x - self.jx
        root = smooth(self.reach, 0.21, 0.94)
        lift = v * root * self.reach
        sx = x + 0.042 * span * lift * beat**2
        sy = y + 0.048 * self.bw * lift * beat
        part = sample(self.rgba, sx, sy)
        part[..., :3] *= (1 + 0.11 * lift * np.cos(phase))[..., None]
        rgb = self.image.astype(np.float32)
        layer = over(self.plate[region], part)
        rgb[region] += (layer - rgb[region]) * smooth(self.reach, 0.14, 0.29)[..., None]
        return rgb

    def install_wing(self, mask):
        wing = clean(mask, self.unit)
        wing = cv2.morphologyEx(wing, cv2.MORPH_CLOSE, kernel(max(2, 4 * self.unit)))
        body = (self.matte > 0) & (wing == 0)
        if wing.sum() < 18 or body.sum() < 18:
            return
        wy, wx = np.where(wing)
        dist = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)[wing > 0]
        at_root = dist <= max(np.percentile(dist, 5), 1.4 * self.unit)
        self.jx = float(np.median(wx[at_root]))
        self.jy = float(np.median(wy[at_root]))
        self.side = 1 if float(wx.mean()) > self.jx else -1
        self.radius = max(5.0, float(np.hypot(wx - self.jx, wy - self.jy).max()))
        # Pull the exterior antialiasing fringe along with the feather tips.
        exterior = self.matte == 0
        feather = np.where(exterior, cv2.dilate(wing, kernel(4 * self.unit)), wing).astype(np.float32)
        feather = np.clip(cv2.GaussianBlur(feather, (0, 0), max(0.5, self.unit * 0.7)) * 1.65, 0, 1)
        # Extend the socket a little underneath the wing. At its base the
        # two textures share the identical transform and cannot open a slit.
        edge = np.hypot(self.x - self.jx, self.y - self.jy) / self.radius
        self.wing = self.rgba * feather[..., None]
        self.rgba = self.rgba * (1 - feather[..., None] * smooth(edge, 0.07, 0.135)[..., None])
        # Fill a short hidden continuation of the wing into its pivot, so
        # the angular coverage still overlaps under a fast downstroke.
        dist, indices = cv2.distanceTransformWithLabels(
            1 - wing, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        rim = (
            (edge < 0.265)
            & (dist < 0.07 * self.radius)
            & (wing == 0)
            & (self.matte > 0)
            & (self.y < self.jy + 0.08 * self.radius)
        )
        self.wing[rim] = self.wing[wing > 0][indices[rim] - 1]
        self.info["wing_joint"] = [round(self.jx, 2), round(self.jy, 2)]
        self.extra["flight_surface"] = feather * self.wing[..., 3]

    def flight(self, x, y, angle, amount):
        # Three shutter samples reproduce the fast return stroke without flipping a wing.
        result = 0
        u = self.unit
        xf = x - self.jx
        yf = y - self.jy
        articulation = smooth(np.hypot(xf, yf) / self.radius, 0.057, 0.24)
        for delta in (-0.115, 0, 0.115):
            t = angle * 17 + delta
            stroke = sin(t) + 0.15 * sin(2 * t + 0.37)
            turn = -self.side * stroke * amount * 0.455
            bend = articulation * turn
            sn, cs = np.sin(bend), np.cos(bend)
            a = self.jx + xf * cs + yf * sn
            b = self.jy + yf * cs - xf * sn
            # Foreshorten the span as the wing rotates out of the picture plane.
            factor = cos(0.86 * amount * (0.47 - 0.47 * stroke))
            a = self.jx + (a - self.jx) * (1 + articulation * (1 / max(0.38, factor) - 1))
            reach = np.clip(np.hypot(a - self.jx, b - self.jy) / self.radius, 0, 1)
            b += reach**2 * articulation * (7.5 * u * amount * cos(t - 0.48))
            fg = sample(self.wing, a, b)
            fg[:, :, :3] *= 1 + 0.12 * amount * cos(t - 0.35)
            result = result + fg
        return result / 3

    def bend(self, x, y, a, v):
        along = self.along
        length = self.bh if self.axis[1] else self.bw
        ax, ay = self.axis
        if self.name == "palm":
            # Leave the wrist and the straight outside crop stationary.
            extension = 0.038 * length * v * (0.5 - 0.5 * cos(a))
            slide = v * length * 0.016 * sin(a)
            return x - self.free * (ax * extension + ay * slide), y - self.free * (
                ay * extension - ax * slide
            )
        if self.name == "perched":
            theta = v * (0.055 * sin(2 * a) + 0.041 * sin(a - 0.8) + 0.022 * sin(5 * a - 0.4))
        elif self.name == "pendulum":
            # Support at the base, with a travelling phase lag and slight elastic recoil.
            theta = (
                0.16 * np.sin(2 * a - 1.25 * along)
                + 0.076 * np.sin(3 * a - 0.78 * along + 0.8)
                + 0.042 * sin(a)
            ) * v
        else:
            theta = (
                0.032 * np.sin(2 * a - 1.3 * along)
                + 0.019 * np.sin(a - 2.05 * along)
                + 0.013 * np.sin(3 * a + x / self.w * 4)
            ) * v
        theta = theta * smooth(along, 0.02, 0.69) * self.type_clearance * self.pinned
        u = self.pivot[0]
        w = self.pivot[1]
        cosq, sinq = np.cos(theta), np.sin(theta)
        return u + cosq * (x - u) + sinq * (y - w), w - sinq * (x - u) + cosq * (y - w)

    def draw(self, p, angle):
        a = angle
        v = self.strength * self.gain
        if self.paired:
            return self.glide(angle, min(v, 1.2))
        region = self.bounds
        x, y = self.x[region], self.y[region]
        scale = v * min(self.unit, self.span / 155)
        if self.attached:
            sx, sy = self.bend(x, y, a, v)
        else:
            if self.name == "buoyant":
                dx = scale * (10.7 * sin(a) + 3.1 * sin(2 * a - 0.6))
                dy = scale * (7.8 * sin(2 * a + 0.6) + 1.9 * sin(3 * a - 0.18))
                spin = 0.058 * v * sin(a - 0.85)
            elif self.name == "hover":
                dx = scale * (11 * sin(a) - 4.2 * sin(2 * a))
                dy = scale * (8.1 * sin(3 * a + 0.4) + 3.1 * sin(5 * a) + 3.4 * cos(a))
                spin = 0.056 * v * cos(a + 0.7)
            elif self.name == "swim":
                dx = scale * 15.1 * sin(a)
                dy = scale * 9.1 * cos(a + 0.3)
                spin = 0.047 * v * sin(2 * a + 0.7)
            else:
                dx = scale * (6.8 * sin(a) + 2.1 * sin(2 * a))
                dy = scale * (10.4 * cos(a - 0.58) + 2.9 * cos(2 * a - 0.44))
                spin = 0.046 * v * sin(a - 1.04)
            sx, sy = rotate(x - dx, y - dy, self.cx, self.cy, spin)
            if self.name == "swim":
                sign = 1 if self.cx < self.x0 + 0.5 * self.bw else -1
                q = 0.5 + sign * (sx - (self.x0 + 0.5 * self.bw)) / self.bw
                mobile = smooth(q, 0.34, 1.12)
                sy += v * self.bw * mobile * (0.058 * np.sin(2 * a - 5 * q) + 0.014 * np.sin(3 * a - 7 * q))
                sx += v * self.bw * 0.008 * mobile * np.cos(2 * a - 5 * q)
            elif self.name == "buoyant":
                hang = smooth((sy - self.y0) / self.bh, 0.51, 0.95)
                sx += scale * hang * (6.4 * sin(a - 0.36) - 2.7 * sin(2 * a + 0.6))
        part = sample(self.rgba, sx, sy)
        if self.name == "stem":
            shade = (
                0.053 * self.free * self.type_clearance * np.sin(2 * a - 3 * self.along + x * (4 / self.w))
            )
            part[:, :, :3] *= (1 + v * shade)[..., None]
        result = self.plate.copy()
        if self.wing is not None:
            result[region] = over(result[region], self.flight(sx, sy, a, min(1.18, v)))
        result[region] = over(result[region], part)
        return result


class AnimalScene(Scene):
    """Keep the muzzle and eyes in a single pose. Let the pinna twitch at its base."""

    def __init__(self, s, strength, eyes, ears, body=()):
        super().__init__(s.image, strength, "animal", s.guard)
        self.light = []
        self.mobility = np.zeros_like(s.guard)
        self.arc = np.zeros_like(s.guard)
        self.gain = np.zeros_like(s.guard)
        self.info["parts"] = [part.label for part in eyes + ears]
        self.source = s.image.astype(np.float32)
        y, x = np.nonzero(union(eyes))
        self.cx, self.cy = float(x.mean()), float(y.mean())
        for part in ears:
            y, x = np.nonzero(part.mask)
            hinge = np.percentile(y, 84)
            base = float(np.median(x[y >= hinge]))
            reach = max(1, hinge - float(y.min()))
            gap = cv2.distanceTransform(1 - part.mask, cv2.DIST_L2, 5)
            along = smooth(hinge - self.y, -0.10 * reach, 0.94 * reach)
            # Keep the base still. The short impulse and slower return have
            # distinct times, unlike the continuous oscillation of loose hair.
            move = along * (1 - smooth(gap, 0.015 * reach, 0.42 * reach))
            sign = 1 if base > self.cx else -1
            self.mobility += move * (hinge - self.y) * sign
            self.arc += move * (self.x - base) * sign
            self.gain = np.maximum(self.gain, move)
        self.breath = 0.0
        for e in eyes:
            x, y, w, h = cv2.boundingRect(e.mask)
            if e.action == "glow":
                # A title box can include a colored iris between white letter
                # strokes. This effect changes light only, never the glyph outline.
                light = e.mask * (1 - smooth(self.source.min(2), 125, 206))
                self.guard = self.guard * (1 - light)
            else:
                light = e.mask * (1 - smooth(self.source.max(2), 152, 232))
            self.light.append(
                (
                    light,
                    self.x - x - 0.43 * w,
                    self.y - y - 0.37 * h,
                    max(0.8, 0.052 * min(h, w)),
                    e.action == "glow",
                )
            )
        if ears:
            # Close-ups have a cropped neck and a clear background above the brow.
            pose = 1 - smooth(self.y / self.h, 0.62, 1)
            if body:
                # Keep the subtle body motion away from unrelated print below the muzzle.
                distance = cv2.distanceTransform(1 - union(body + ears + eyes), cv2.DIST_L2, 5)
                pose *= 1 - smooth(distance, 2 * self.unit, 15 * self.unit)
                clearance = cv2.distanceTransform(np.uint8(self.guard < 0.1), cv2.DIST_L2, 5)
                rest = smooth(clearance, self.unit, 36 * self.unit)
                self.mobility *= rest
                self.arc *= rest
                self.gain *= rest
                pose *= rest
            self.breath = pose * smooth(self.y / self.h, 0, 0.13)
        self.control = np.maximum(self.gain, union(eyes) * 0.49)
        self.control = np.maximum(self.control, self.breath * 0.36)

    def draw(self, p, a):
        amp = self.strength
        rgb = self.source.copy()
        for area, x, y, r, glow in self.light:
            pulse = 0.5 + 0.5 * cos(2 * a + 0.4)
            reflection = np.exp(-((x / r - 1.71 * sin(a)) ** 2 + (y / r - 0.8 * cos(a)) ** 2))
            beam = 0.0
            if glow:
                beam = 0.38 * np.exp(-((x / r - 5 * sin(a - 0.6)) ** 2 * 0.095 + (y / r) ** 2 * 0.022))
                rgb += (self.source * np.float32([0.08, 0.43, 0.38])) * (area * pulse * amp)[..., None]
            light = amp * area * ((0.18 + 0.45 * pulse) * reflection + beam)
            rgb += (255 - rgb) * light[..., None]
        if not self.mobility.any():
            return rgb
        snap = (0.5 + 0.5 * cos(a - 2.55)) ** 55
        settle = (0.5 + 0.5 * cos(a - 2.97)) ** 42
        angle = amp * (0.097 * snap - 0.034 * settle + 0.014 * sin(2 * a - 0.34))
        dx = angle * self.mobility + self.breath * amp * self.unit * (1.16 * sin(a) + 0.5 * cos(2 * a))
        dy = angle * self.arc + self.breath * amp * self.unit * (2.36 * sin(2 * a - 0.79) + 1.14 * cos(a))
        rgb *= 1 + (angle * 0.8 * self.gain)[..., None]
        return remap(rgb, self.x - dx, self.y - dy)
