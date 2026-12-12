"""Use depth contrast to distinguish a suspended subject from a grounded silhouette."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..planner import blur, isolate
from .core import Scene, advect, biggest, kernel, remap, smooth, split_layer


def relief(s):
    """A floor gradient alone should not select one large foreground object."""
    d = s.depth
    low = np.quantile(d, 0.12, axis=1).astype(np.float32)
    low = cv2.GaussianBlur(low[:, None], (1, 0), max(1.0, 11 * s.unit))
    z = d - low
    level = float(np.percentile(z, 95))
    region = biggest(
        cv2.morphologyEx((z > max(0.18, 0.41 * level)).astype(np.uint8), cv2.MORPH_CLOSE, kernel(2 * s.unit))
    )
    return region, level, z


def floating_mask(s, region, z):
    """Find the boundary in the original colors and recover narrow gaps between fingers."""
    u = s.unit
    reach = cv2.dilate(region, kernel(max(1, u * 7))).astype(np.float32)
    soft = blur(region.astype(np.float32), max(0.8, 4.8 * u))
    guide = (0.35 * soft + 0.65 * smooth(z, 0.04, 0.70)) * reach
    cut = isolate(s.image, guide, wide=True)
    if cut is None:
        return None
    if (cut & region).sum() < 0.83 * region.sum() or cut.sum() > 1.22 * region.sum():
        return None
    return cut


def foreground(s, strength):
    if s.depth is None:
        return None
    grounded = s.score("animal") > 0.58
    figure = s.peak("figure") > 0.24 and s.peak("face") > 0.24
    # A small detached emblem can float even with no identifiable sky behind it.
    reduced = s.image[::6, ::6].astype(np.float32)
    backdrop = np.median(reduced, axis=(0, 1))
    plain = (np.abs(reduced - backdrop).max(2) < 14).mean() > 0.68
    sky = s.peak("sky") >= 0.42 and s.maps["sky"].mean() >= 0.15
    if not (grounded or figure or plain or sky):
        return None
    mask, level, z = relief(s)
    if not 0.03 < mask.mean() < 0.50 or level < 0.43:
        return None
    if s.guard[mask > 0].mean() > 0.15:
        return None
    h, w = mask.shape
    x, y, a, b = cv2.boundingRect(mask)
    floor = np.median(s.depth[-max(1, h // 12) :]) > 0.45
    resting = floor and a > b and y + b > 0.65 * h and (figure or s.score("figure", "animal") > 0.45)
    if (grounded or resting) and a > 0.26 * w and b > 0.20 * h:
        return GroundScene(s, strength, mask)
    isolated = plain and not sky and mask.mean() < 0.19 and min(x, y, w - x - a, h - y - b) > 0.15 * min(w, h)
    if not isolated and (floor or not sky):
        return None
    if min(x, y, w - x - a, h - y - b) < 0.042 * min(w, h) or level < 0.56:
        return None
    if np.median(s.depth[mask > 0]) < 0.60 or a > 3.2 * b:
        return None
    cut = floating_mask(s, mask, z)
    if cut is not None:
        return DriftScene(s, strength, cut, isolated)


class DriftScene(Scene):
    """Move a disconnected shape once and keep the distant painted sky continuous."""

    def __init__(self, s, strength, mask, isolated=False):
        super().__init__(s.image, strength, "pulse" if isolated else "suspended", s.guard)
        self.isolated = isolated
        self.cutout = self.matte = mask
        self.plate, self.rgba = split_layer(self.image, mask, s.unit, fringe=True)
        u = self.unit
        x0, y0, a, b = cv2.boundingRect(mask)
        cy, cx = np.nonzero(mask)
        self.xx = self.x - float(cx.mean())
        self.yy = self.y - float(cy.mean())
        free = min(x0, y0, self.w - x0 - a, self.h - y0 - b)
        self.room = min(1.0, free / max(1.0, 0.062 * min(self.w, self.h)))
        sky = smooth(s.field("sky"), 0.09, 0.48)
        text = cv2.distanceTransform((s.guard < 0.05).astype(np.uint8), cv2.DIST_L2, 5)
        self.control = sky * smooth(text, 0, 34 * u) * (0.18 + 0.16 * s.motion)
        self.air = self.control.copy()
        self.control = np.maximum(self.control, mask)
        self.glow = blur(mask.astype(np.float32), max(1.0, 16 * u)) * (1 - self.guard)
        self.wave = tau * (self.x / self.w * 0.95 + self.y / self.h * 0.54)
        self.info = {"depth_median": round(float(np.median(s.depth[mask > 0])), 3)}

    def draw(self, p, angle):
        amp = self.strength * self.room
        u = amp * self.unit
        tx = u * (4.7 * sin(angle - 0.36) + 1.25 * sin(2 * angle - 0.08))
        ty = u * (-11.1 * cos(angle - 0.45) + 2.75 * sin(2 * angle - 0.41))
        tilt = amp * (0.040 * sin(angle - 0.82) + 0.012 * cos(2 * angle + 0.29))
        if self.isolated:
            # Paired impulses and a long rest change the scale of a detached mark.
            beat = 4 * angle
            impulse = np.exp(7 * (cos(beat) - 1)) + 0.56 * np.exp(11 * (cos(beat - 1.52) - 1))
            scale = 1 + amp * (0.064 * float(impulse) - 0.012)
            tx *= 0.45
            ty *= 0.45
            tilt *= 0.45
        else:
            scale = 1.0
        sx = self.x - tx + self.xx * (cos(tilt) / scale - 1) + self.yy * (sin(tilt) / scale)
        sy = self.y - ty + self.yy * (cos(tilt) / scale - 1) - self.xx * (sin(tilt) / scale)
        fg = remap(self.rgba, sx, sy, clear=True)
        breeze = np.sin(self.wave - angle)
        plate = remap(
            self.plate,
            self.x - u * self.air * (13.2 * sin(angle) + 6.2 * breeze),
            self.y - u * self.air * (4 * breeze),
        )
        sun = 0.57 + 0.43 * sin(angle + 0.37)
        plate += self.strength * (self.glow * sun * 48 + self.air * breeze * 24)[..., None]
        shade = (1.0 + amp * (0.082 * sin(angle + 0.36) + 0.046 * breeze))[..., None]
        return plate * (1 - fg[:, :, 3:]) + fg[:, :, :3] * shade


class GroundScene(Scene):
    """Anchor ground contact and let narrower silhouette ends move more than the torso."""

    def __init__(self, s, strength, mask):
        super().__init__(s.image, strength, "grounded", s.guard)
        self.matte = mask
        u = self.unit
        x, y, w, h = cv2.boundingRect(mask)
        xx = (self.x - x) / w
        yy = (self.y - y) / h
        inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        self.near = (1 - smooth(outside, 3 * u, (18 + 13 * strength) * u)) * (1 - smooth(yy, 0.47, 0.87))
        self.near *= 1 - self.guard
        width = cv2.dilate(inside, kernel(max(2, 7 * u)))
        thin = 1 - smooth(width / max(w, h), 0.048, 0.12)
        fringe = smooth(np.abs(xx - 0.5), 0.21, 0.48)
        self.ends = blur(thin * fringe, max(1.0, 6 * u))
        self.lateral = np.tanh(4 * (xx - 0.5))
        self.ribs = blur(smooth(inside, 2 * u, 54 * u), max(1.0, 24 * u))
        # Legs can meet the ground at almost the same estimated depth.
        # Stop the grass flow across the full contact area, including gaps between feet.
        contact = smooth(yy, 0.40, 0.69) * (1 - smooth(np.abs(xx - 0.5), 0.48, 0.66))
        self.natural = smooth(outside, 2 * u, 29 * u) * (1 - self.guard) * (1 - contact)
        self.sky = smooth(s.field("sky"), 0.18, 0.71) * self.natural
        self.grass = self.natural * (1 - self.sky) * smooth(yy, 0.08, 0.61) * (0.25 + 0.75 * s.motion)
        self.control = np.maximum.reduce(
            [self.near * (0.44 + 0.56 * self.ends), 0.27 * self.grass, 0.54 * self.sky]
        )
        self.phase = tau * (self.x / self.w * 1.63 + 0.62 * self.y / self.h)
        self.ripple = tau * (self.x / self.w * 3.1 - self.y / self.h * 2.2)

    def draw(self, p, angle):
        u = self.unit * self.strength
        pulse = sin(2 * angle - 0.48) + 0.33 * sin(angle - 0.16)
        flick = np.exp((np.cos(angle - 0.93 * self.lateral) - 1) * 13.0)
        flick -= 0.74 * np.exp((np.cos(angle - 0.93 * self.lateral - 0.42) - 1) * 18.0)
        gust = np.sin(self.phase - angle)
        dx = self.near * (1.4 * self.lateral * pulse + 3.6 * flick * self.ends)
        dy = self.near * (-2.35 * pulse + flick * self.ends * 8.2 + 0.85 * np.sin(self.phase - 2 * angle))
        dx += self.grass * (1.14 * gust + 0.77 * np.sin(self.ripple - 2 * angle)) + self.sky * (5.2 * gust)
        dy += self.grass * 0.55 * gust
        result = advect(self.image, self.x, self.y, u * dx, u * dy, self.strength).astype(np.float32)
        glow = 0.052 * gust * self.natural + 0.022 * self.ribs * pulse
        return result * (1 + self.strength * glow)[..., None]
