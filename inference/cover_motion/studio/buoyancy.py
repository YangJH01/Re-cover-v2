"""Buoyancy, delayed limb motion, depth-dependent refraction and rising air."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur, peak
from .core import Scene, advect, biggest, kernel, patch, smooth


def underwater_candidate(image, materials):
    water = materials["water"]
    figure = materials["figure"]
    if water.mean() < 0.17 or peak(water) < 0.43 or peak(figure) < 0.39:
        return False
    # A person in front of distant water does not necessarily float.
    sample = cv2.resize(image, (figure.shape[1], figure.shape[0]), interpolation=cv2.INTER_AREA)
    r, g, b = sample.astype(np.float32).transpose(2, 0, 1)
    cool = (b > 1.22 * r) & (b > 0.9 * g) & (b - r > 12)
    subject = figure > max(0.29, 0.68 * peak(figure))
    if not 0.018 < subject.mean() < 0.48 or cool.mean() < 0.38:
        return False
    below = np.nonzero(subject)[0].mean() / len(figure)
    return below > 0.34 and np.median(b[subject]) < np.median(b[cool])


def pose(angle, unit):
    # Slow heave and a smaller return swell are out of phase with lateral drift.
    return (
        unit * (6.5 * cos(angle + 0.1) + 1.25 * sin(2 * angle - 0.4)),
        unit * (-12.8 * sin(angle - 0.35) - 2.25 * sin(2 * angle + 0.12)),
        0.059 * sin(angle - 1.24) + 0.016 * sin(2 * angle + 0.57),
    )


def _limbs(rgb, strength, face, subject, center, span):
    """Find small peripheral highlights on the figure. Use a soft torsion around each attachment."""
    _h, _w = face.shape
    gray = rgb.astype(np.float32).mean(2)
    threshold = max(30, float(np.percentile(gray[subject], 96)))
    mask = ((strength > 0.25) & (face < 0.45) & (gray > threshold)).astype(np.uint8)
    _n, _labels, stats, c = cv2.connectedComponentsWithStats(mask)
    cx, cy = center
    peaks = []
    for j in np.argsort(-stats[1:, 4]) + 1:
        x, y = c[j].tolist()
        if not (0.0005 * span**2 < stats[j, 4] < 0.03 * span**2):
            continue
        if not 0.26 < np.hypot(x - cx, y - cy) / span < 0.7:
            continue
        if face[round(y), round(x)] > 0.39:
            continue
        if all(np.hypot(x - a, y - b) > 0.19 * span for a, b in peaks):
            peaks.append((x, y))
        if len(peaks) >= 4:
            break
    return peaks


def _bubbles(seed, origin_x, origin_y, unit, amp):
    """Emitter position follows the pose at release. Each particle is evaluated from absolute age."""
    rng = np.random.default_rng(seed)
    particles = []
    for group, number in zip((0.045, 0.29, 0.61, 0.81), (8, 5, 11, 4), strict=True):
        for _ in range(number):
            t = (group + rng.uniform(-0.044, 0.060)) % 1
            tx, ty, _ = pose(t * tau, unit * amp)
            particles.append(
                (
                    t,
                    origin_x + tx + rng.uniform(-3.7, 3.7) * unit,
                    origin_y + ty,
                    rng.uniform(0.58, 0.93),
                    rng.uniform(-27.0, 12.0) * unit,
                    rng.uniform(0.7, 2.35) * unit,
                    rng.uniform(0, tau),
                )
            )
    return particles


class BuoyancyScene(Scene):
    def __init__(self, image, strength, m, guard, near=None):
        super().__init__(image, strength, "buoyancy", guard)
        h, w = self.h, self.w
        u = self.unit
        figure = patch((w, h), m["figure"])
        face = patch((w, h), m["face"])
        hair = patch((w, h), m["hair"])
        mask = biggest(figure > max(0.25, 0.58 * peak(figure)))
        # Retain an arm against dark water when it sits on the same depth plane.
        refined = False
        if (
            near is not None
            and 0.55 * mask.sum() < near.sum() < 1.35 * mask.sum()
            and (near & mask).sum() > 0.75 * near.sum()
        ):
            mask = near
            refined = True
        self.matte = mask
        y, x = np.nonzero(mask)
        self.cx, self.cy = float(np.mean(x)), float(np.mean(y))
        self.span = max(12, float(np.ptp(x)), float(np.ptp(y)))
        # The displaced silhouette and a collar of almost textureless water share a rigid transform.
        influence = cv2.dilate(mask, kernel(max(3, 0.114 * self.span)))
        support = blur(influence.astype(np.float32), max(1.0, 0.085 * self.span))
        self.body = smooth(support, 0.05, 0.88)
        self.limbs = []
        joints = _limbs(image, figure, face, mask > 0, (self.cx, self.cy), self.span)
        for i, (jx, jy) in enumerate(joints):
            radius = 0.205 * self.span
            dx, dy = self.x - jx, self.y - jy
            weight = np.exp(-(dx * dx + dy * dy) / (radius**2)) * self.body
            weight *= 1 - smooth(face, 0.35, 0.60)
            self.limbs.append(
                (
                    weight * ((1 - 0.53) * (jx - self.cx) + dx),
                    weight * ((1 - 0.53) * (jy - self.cy) + dy),
                    1.2 + i * 1.76,
                )
            )
        self.cloth = smooth((self.y - self.cy) / self.span, -0.06, 0.37) * self.body
        self.hair = smooth(hair, 0.10, 0.4) * self.body * (1 - smooth(face, 0.17, 0.48))
        self.offset_x = (self.x - self.cx) * self.body
        self.offset_y = (self.y - self.cy) * self.body
        gray = image.astype(np.float32).mean(2)
        light = blur(gray * face**1.35 * figure, max(1, 2 * u))
        fy, fx = np.unravel_index(light.argmax(), light.shape)
        self.particles = []
        self.source = image
        self.plate = None
        if face.max() > 0.36 and light[fy, fx] > 4:
            box = biggest((gray > max(32, gray[fy, fx] * 0.31)) & (face > 0.21) & (figure > 0.25))
            ys, xs = np.nonzero(box)
            if len(xs) > 5:
                side = 1 if self.cx > fx else -1
                fx = float(np.percentile(xs, 90 if side > 0 else 10))
                fy = float(np.median(ys))
            self.particles = _bubbles(712, float(fx), float(fy), u, self.strength)
            # Replace original static specks only inside the narrow emitter plume.
            plume = (abs(self.x - fx) < 0.079 * w) & (self.y < fy - 3 * u)
            points = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel(max(2, 4 * u)))
            _count, labels, stats, _ = cv2.connectedComponentsWithStats(
                ((points > 13) & plume).astype(np.uint8)
            )
            keep = (stats[:, 4] <= 18 * u * u) & (stats[:, 4] >= 1)
            keep[0] = False
            specks = cv2.dilate(keep[labels].astype(np.uint8), kernel(max(1, u)))
            src = cv2.inpaint(image, specks, 2, cv2.INPAINT_NS)
            self.source = cv2.addWeighted(image, 1 - min(1, self.strength), src, min(1, self.strength), 0)
            self.extra["plume"] = specks
        self.info = {
            "pivot": [round(self.cx, 1), round(self.cy, 1)],
            "extremities": len(joints),
            "particles": len(self.particles),
            "depth_support": refined,
        }
        # Calculate the smooth wave field on a half-resolution grid.
        hh, ww = h // 2, w // 2
        sy, sx = np.indices((hh, ww), np.float32)
        sy /= hh
        sx /= ww
        self.a = tau * (4.0 * sx + 7.6 * sy)
        self.b = tau * (-2.35 * sx + 11.5 * sy)
        self.c = tau * (5.65 * sx - 3.75 * sy)
        self.depth = np.exp(-sy * 7.75)
        self.shaft = (sx - 0.35 * sy) * tau
        surface = 0.38 + 5 * self.depth
        self.strengths = surface * (0.85 * self.strength / (1 + 0.46 * max(0.0, self.strength - 1))) * u
        self.control = np.maximum(self.body, patch((w, h), surface / 6.0))
        self.extra["body"] = self.body
        cool = image[image[:, :, 2] > image[:, :, 0]]
        color = cool.mean(axis=0) if len(cool) else None
        self.tint = (
            np.array([0.48, 0.78, 1.0], np.float32)
            if color is None
            else (
                0.65 * np.array([0.48, 0.78, 1.0], np.float32)
                + 0.35 * color.astype(np.float32) / max(1.0, float(color.max()))
            )
        )
        self.local = np.arange(-10, 11, dtype=np.float32)

    def glints(self, rgb, p):
        h, w = self.h, self.w
        for t, x0, y0, lifetime, drift, radius, phase in self.particles:
            age = (p - t) % 1 / lifetime
            if age >= 1:
                continue
            amount = smooth(age, 0, 0.065) * (1 - smooth(age, 0.80, 1)) * self.strength
            x = x0 + drift * age + 5 * self.unit * (sin(phase + tau * age * 1.55) - sin(phase))
            y = y0 * (1 - age * (0.79 + 0.21 * age))
            r = max(0.65, radius * (0.75 + 0.55 * age))
            xi, yi = round(x), round(y)
            pad = max(3, min(10, int(r * 2 + 2)))
            if not (pad <= xi < w - pad and pad <= yi < h - pad):
                continue
            d = self.local[10 - pad : 11 + pad]
            xx, yy = (d[None, :] + xi - x) / r, (d[:, None] + yi - y) / r
            norm = xx * xx + yy * yy
            rim = np.exp(-((norm - 0.75) ** 2) * 2.7)
            streak = np.exp(-((xx + 0.32) ** 2 + (yy + 0.47) ** 2) * 3.4)
            light = (rim * (33 - yy * 16) + streak * 108 - 13 * np.exp(-norm * 3)) * amount
            roi = rgb[yi - pad : yi + pad + 1, xi - pad : xi + pad + 1]
            roi += light[..., None] * np.array([0.78, 0.9, 1], np.float32)

    def draw(self, p, angle):
        u = self.unit * self.strength
        tx, ty, rotation = pose(angle, self.unit)
        theta = rotation * self.strength
        dx = self.body * (tx * self.strength) + self.offset_x * (1 - cos(theta)) - self.offset_y * sin(theta)
        dy = self.body * (ty * self.strength) + self.offset_y * (1 - cos(theta)) + self.offset_x * sin(theta)
        for ax, ay, phase in self.limbs:
            bend = self.strength * (0.072 * sin(2 * angle - phase) + 0.036 * cos(angle - 1.5 * phase))
            dx -= bend * ay
            dy += bend * ax
        dx += self.cloth * (4.6 * u * np.sin(2 * angle - 0.024 * self.y / self.unit))
        dx += self.hair * (2.75 * u * np.sin(angle + 0.036 * self.y / self.unit))
        dy += self.cloth * (2.0 * u * np.cos(2 * angle - 0.021 * self.x / self.unit))
        size = (self.w, self.h)
        a = np.sin(self.a + 2 * angle)
        b = np.sin(self.b - 3 * angle)
        c = np.cos(self.c + angle)
        wave_x = patch(size, self.strengths * (a + 0.54 * b + 0.45 * c))
        wave_y = patch(size, self.strengths * (0.4 * a - 0.46 * b + 0.35 * c))
        if self.plate is None:
            dx += wave_x * (1 - self.body)
            dy += wave_y * (1 - self.body)
        result = advect(self.source, self.x, self.y, dx, dy, self.strength).astype(np.float32)
        if self.plate is not None:
            # Apply refraction to the restored water behind the moving body.
            # Warping transparent foreground pixels has no effect on the plate.
            water = advect(self.plate, self.x, self.y, wave_x, wave_y, self.strength)
            result = result[:, :, :3] + water * (1 - result[:, :, 3:])
        # Light passing through the surface spreads and attenuates with depth.
        phase = self.shaft + 0.08 * a + 0.11 * b
        shafts = (
            0.55 * np.sin(phase * 1.52 + angle)
            + 0.37 * np.cos(phase * 4.5 - angle)
            + 0.12 * np.sin(phase * 11 + 2 * angle)
        )
        ripples = 0.55 * a + 0.35 * b + 0.2 * c
        caustic = np.maximum(0, ripples) ** 5
        glow = patch(
            size,
            (self.depth * (7.0 * caustic + 4.0 * ripples) + shafts * (1.7 + 2 * self.depth)),
        )
        bright = patch(size, 0.10 * self.depth * a + 0.042 * shafts)
        result *= 1 + self.strength * bright[..., None]
        result += self.tint[None, None, :] * (self.strength * glow * (1 - 0.63 * self.body))[..., None]
        self.glints(result, p)
        return result
