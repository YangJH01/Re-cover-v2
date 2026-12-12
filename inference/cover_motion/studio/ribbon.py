"""A letter printed on a wrapped strip should follow the fabric, not pin it in place."""

from math import tau

import cv2
import numpy as np

from ..planner import peak
from .core import Scene, biggest, kernel, remap, smooth, split_layer


def ribbon_mask(image, detected, fabric):
    h, w = detected.shape
    unit = min(w, h) / 640
    if detected.mean() < 0.055 or peak(fabric) < 0.15:
        return None
    _, _, boxes, centers = cv2.connectedComponentsWithStats((detected > 0.5).astype(np.uint8))
    bands = [
        i for i, (_, _, width, height, _) in enumerate(boxes) if i and width > 0.37 * w and width > 2 * height
    ]
    if len(bands) < 2:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 1]
    white = float(np.percentile(gray[detected > 0.5], 75))
    if white < 157:
        return None
    paper = ((gray > white * 0.74) & (saturation < 138)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(paper)
    mask = np.zeros_like(paper)
    for i in range(1, n):
        _x0, _y0, cw, ch, area = map(int, stats[i])
        if area < 0.0030 * h * w or cw < 0.07 * w or cw < 0.78 * ch:
            continue
        contours = cv2.findContours(
            (labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel(6 * unit))
    # Include glyphs and interior hatching while leaving the space between bands open.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - mask)
    fill = stats[:, 4] < 0.024 * h * w
    fill[0] = True
    mask = fill[labels].astype(np.uint8)
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    mask[(dist < 7 * unit) & (gray < 39)] = 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel(4 * unit))
    # Thin inked tips may have little of the paper color left. Propagate along the ink,
    # stopping when another high-contrast object is attached to the same outline.
    radius = max(2, round(10 * unit))
    other = (gray > 50) & (saturation > 115) & (mask == 0)
    obstructions = cv2.boxFilter(other.astype(np.float32), -1, (2 * radius + 1,) * 2)
    allow = (obstructions < 0.20) & ((gray < 26) | ((saturation < 119) & (gray > 125)))
    for _ in range(10):
        mask |= cv2.dilate(mask, kernel(4 * unit)) & allow
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel(3 * unit))
    if not 0.11 < mask.mean() < 0.64 or np.mean(mask[detected > 0.5]) < 0.68:
        return None
    return mask, boxes[bands], centers[bands], obstructions


class RibbonScene(Scene):
    def __init__(self, image, strength, detected, seg, motion=None):
        mask, boxes, centers, block = seg
        h, w = mask.shape
        unit = min(h, w) / 640
        # Protect only captions that do not belong to the strips.
        guard = detected * (1 - cv2.dilate(mask, kernel(6 * unit)))
        super().__init__(image, strength, "printed-ribbon", guard)
        self.matte = mask
        self.cutout = mask
        self.shadow = None
        self.plate, self.rgba = split_layer(image, mask, unit)
        order = centers[:, 1].argsort()
        top, bottom = order[0], order[-1]
        first, last = centers[top, 1].item(), centers[bottom, 1].item()
        span = max(last - first, 0.16 * h)
        left = float(np.min(boxes[:, 0]))
        right = float(np.max(boxes[:, 0] + boxes[:, 2]))
        x0, _y0, cw, _ch = cv2.boundingRect(mask)
        xx = (self.x - left) / (right - left)
        yy = (self.y - first) / span
        # Top and bottom ends are free. Curves at the fold under the fixed surface are tensioned.
        upper = (1 - smooth(yy, -0.92, -0.27)) * smooth(self.x, x0, x0 + 0.52 * cw)
        lower = smooth(self.x, float(boxes[bottom, 0] + 0.70 * boxes[bottom, 2]), x0 + cw) * smooth(
            yy, 0.38, 0.84
        )
        self.tips = upper + lower
        self.fold = smooth(yy, 0.20, 0.84)
        contact = cv2.dilate((block > 0.24).astype(np.float32), kernel(6 * unit))
        clamp = cv2.GaussianBlur(contact, (0, 0), max(1.0, unit * 22), sigmaY=max(1.0, unit * 12))
        self.tension = 1 - smooth(clamp, 0.025, 0.70)
        # The top fold wraps behind an object. Keep its contact and any
        # protruding finial fixed rather than duplicating a dark vertical line.
        obstruction = biggest((block > 0.43) & (self.y < first - 0.20 * span))
        _, crest, base_width, _ = cv2.boundingRect(obstruction)
        if base_width > 0.25 * cw:
            xs = np.nonzero(obstruction[: crest + max(3, round(0.034 * span))])[1]
            apex = float(np.median(xs))
            fixed = 1 - smooth(np.abs(self.x - apex), 0.032 * base_width, 0.32 * base_width)
            self.tension *= 1 - fixed * (1 - smooth(self.y, crest, first - 0.14 * span))
        envelope = 0.66 + 0.34 * np.sin(np.pi * xx).clip(0, 1)
        # The sampled field must slow down gradually at a pinned boundary.
        # Without a slope bound even a two-pixel hatch can balloon into a blot.
        upper_stop = (block > 0.135) & (self.y < first - 0.20 * span)
        fixed = (self.tension <= 0.015) | upper_stop
        distance = cv2.distanceTransform((~fixed).astype(np.uint8), cv2.DIST_L2, 5)
        available = np.maximum(distance - 1.7 * unit, 0)
        self.guard = np.maximum(self.guard, upper_stop.astype(np.float32))
        amplitude = unit * strength * (envelope + 1.9 * self.tips) * self.tension
        if motion is not None:
            amplitude *= 0.84 + 0.36 * motion
        self.amp = np.minimum(amplitude, available / 24.0)
        self.shading = smooth(available, 0, 9 * unit) * (0.55 + 0.45 * self.tension)
        self.wave = tau * (xx * 0.88 + 0.22 * self.fold)
        self.harmonic = tau * (xx * 1.43 - 0.12 * yy)
        self.control = mask * (self.amp / (2.93 * unit * max(0.01, strength))).clip(0, 1)
        self.extra = {"lettering": detected * mask, "free_ends": self.tips * mask}
        self.info = {
            "bands": len(boxes),
            "letter_attachment": round(float(mask[detected > 0].mean()), 4),
        }

    def draw(self, p, angle):
        wave = self.wave - 2 * angle
        short = self.harmonic - 3 * angle
        dy = self.amp * (5.45 * np.sin(wave) + 1.72 * np.sin(short) + 1.45 * np.sin(0.37 * self.wave - angle))
        dx = self.amp * (1.86 * np.cos(wave) + 0.78 * np.sin(angle - self.harmonic))
        dx, dy = self.steer(dx, dy, 0.10)
        fg = remap(self.rgba, self.x - dx, self.y - dy, clear=True)
        shade = 1 + self.strength * (0.059 * np.cos(wave) + 0.023 * np.sin(short)) * self.shading
        plate = self.plate
        if self.shadow is not None:
            # Cast from the moving contour, including only the delta from the painted shadow.
            moving = cv2.GaussianBlur(fg[:, :, 3], (0, 0), max(1, 6 * self.unit))
            offset = round(5 * self.unit)
            change = moving - self.shadow
            if 0 < offset < self.h:
                change[offset:] = change[:-offset].copy()
                change[:offset] = 0
            plate = plate * (1 - 0.24 * change * self.tips.clip(0, 1))[..., None]
        return plate * (1 - fg[:, :, 3:]) + fg[:, :, :3] * shade[..., None]
