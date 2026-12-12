"""Give small, detached bird silhouettes independent wing joints."""

from math import cos, sin, tau

import cv2
import numpy as np

from ..studio.core import Scene, kernel, patch, remap, smooth


def flying_birds(s, evidence, strength):
    bird = evidence.details["bird"]
    wing = evidence.details["wing"]
    animal = evidence.actors["animal"]
    if bird.max() < 10 or wing.max() < 3.6 or animal.max() < 0.44:
        return None
    image, u, (w, h) = s.image, s.unit, s.grid
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Look for small dark marks against a locally uniform sky. The head
    # alone can be fooled by a flock printed on a larger subject.
    sky = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel(max(2, 15 * u)))
    response = cv2.subtract(sky, gray)
    cues = [patch(s.grid, v) for v in (bird, wing, animal)] + [response]
    _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(response > 23))
    parts = []
    for i, (x, y, a, b, area) in enumerate(stats[1:], 1):
        if not (
            9 * u <= max(a, b) < 168 * u
            and min(a, b) >= 2.5 * u
            and 10 * u * u < area < 0.007 * w * h
        ):
            continue
        roi = np.s_[y : y + b, x : x + a]
        mark = ids[roi] == i
        if area >= 0.63 * a * b or sky[roi].std() >= 13:
            continue
        if any(
            field[roi][mark].mean() < lo for field, lo in zip(cues, (8, 3.6, 0.08, 32))
        ):
            continue
        # A white printed letter can enclose an island of background.
        # Reject it unless the mark is darker than the actual surround.
        margin = max(3, round(12 * u))
        around = gray[
            max(0, y - margin) : y + b + margin, max(0, x - margin) : x + a + margin
        ]
        if np.median(around) - gray[roi][mark].mean() < 22:
            continue
        sy, sx = np.nonzero(mark)
        pts = np.column_stack((sx + x, sy + y)).astype(np.float32)
        pivot, axes, values = cv2.PCACompute2(pts, mean=None)
        ratio = float(np.sqrt((values[0, 0] + 1) / (values[1, 0] + 1)))
        length = float(np.ptp(pts @ axes[0]))
        if length > 12 * u and ratio > 1.15:
            parts.append((i, pivot[0], axes[0], length, ratio))
    if not parts:
        return None
    active = np.uint8(np.isin(ids, [p[0] for p in parts]))
    if active.mean() > 0.15:
        return None
    # A text detector sometimes marks each small silhouette as a word.
    # Only release the detected components. Any explicit hold from the
    # editor is applied later, outside this automatic decision.
    band = cv2.dilate(active, kernel(max(1, 4.2 * u)))
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, kernel(max(1, 3 * u)))
    locks = s.guard * (1 - band)
    base = cv2.inpaint(image, band, max(1, round(4 * u)), cv2.INPAINT_NS).astype(
        np.float32
    )
    _, nearest = cv2.distanceTransformWithLabels(
        1 - active, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    owner = ids[active > 0][nearest - 1]
    # Keep actual neighboring printed strokes fixed, but allow the wings
    # to cross the empty part of a wrongly recognized word rectangle.
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel(max(1, 4 * u)))
    writing = ((response > 18) | (bright > 15)) & (locks > 0.2)
    fixed = cv2.dilate(np.uint8(writing), kernel(max(1, 2 * u))) * (
        1 - cv2.dilate(active, kernel(max(2, 7 * u)))
    )
    return Flock(s, strength, fixed, base, owner, parts)


class Flock(Scene):
    def __init__(self, s, strength, fixed, base, owner, parts):
        super().__init__(s.image, strength, "flock", fixed)
        self.base = base
        self.birds = []
        mean_size = float(np.median([v[3] for v in parts]))
        self.info["silhouettes"] = len(parts)
        residual = self.image - base
        for n, (i, pivot, axis, length, ratio) in enumerate(parts):
            cx, cy = pivot
            # Crop the layer with room for both bank and glide.
            radius = round(length * (0.82 + 0.36 * strength)) + 8
            x0, y0 = max(0, int(cx) - radius), max(0, int(cy) - radius)
            roi = np.s_[y0 : int(cy) + radius, x0 : int(cx) + radius]
            keep = owner[roi] == i
            cut = keep[..., None] * residual[roi]
            phase = tau * (0.0025 * cx + 0.0007 * cy + 0.37 * n)
            # Neighbors glide in formation. Their wingbeat phases still vary.
            glide = tau * (0.00075 * cx + 0.00052 * cy) / max(self.unit, 0.1)
            drift = 0.55 * mean_size + 0.45 * length
            if axis[np.argmax(abs(axis))] < 0:
                axis = -axis
            lift = min(1, max(0.2, (ratio - 1) * 0.73))
            self.birds.append(
                (
                    roi,
                    cut,
                    self.x[roi] - cx,
                    self.y[roi] - cy,
                    cx - x0,
                    cy - y0,
                    *axis,
                    phase,
                    4 + n % 3,
                    length,
                    lift,
                    glide,
                    drift,
                )
            )
        self.control = np.max(abs(residual), axis=2).clip(0, 1)

    def draw(self, p, a):
        result = self.base.copy()
        score = np.zeros((self.h, self.w), np.float32)
        for (
            roi,
            cut,
            x,
            y,
            cx,
            cy,
            ux,
            uy,
            phase,
            rate,
            size,
            lift,
            glide,
            drift,
        ) in self.birds:
            beat = phase + rate * a + 0.23 * sin(a + phase)
            # The glide is perpendicular to the long axis of each wing.
            travel = self.strength * size
            forward = (
                drift
                * self.strength
                * (0.19 * sin(a + glide) + 0.035 * sin(2 * a + phase))
            )
            lateral = (
                drift
                * self.strength
                * (0.081 * sin(2 * a + 1.36 * glide) + 0.014 * sin(beat))
            )
            bank = 0.098 * self.strength * sin(2 * a + phase + 0.65)
            span = ux * x + uy * y - lateral
            chord = ux * y - uy * x - forward
            k = span * cos(bank) + chord * sin(bank)
            q = chord * cos(bank) - span * sin(bank)
            # Keep the chest intact. At each stroke the tips bend a little
            # later and their projected span shortens.
            tip = smooth(np.abs(k) / size, 0.058, 0.56)
            phi = beat - 0.62 * tip
            k *= 1 + (0.16 - 0.16 * np.cos(phi)) * tip * lift * self.strength
            q -= travel * tip * 0.115 * np.sin(phi) * lift
            moved = remap(cut, cx + ux * k - uy * q, cy + uy * k + ux * q, clear=True)
            # Keep one silhouette at crossings rather than adding their shadows.
            power = cv2.cvtColor(cv2.absdiff(moved, 0.0), cv2.COLOR_RGB2GRAY)
            take = cv2.compare(power, score[roi], cv2.CMP_GT)
            cv2.copyTo(power, take, score[roi])
            cv2.add(self.base[roi], moved, result[roi], mask=take)
        return result
