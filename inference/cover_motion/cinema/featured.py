"""Refine authored motion primitives with matching scene regions and clean background plates."""

import cv2
import numpy as np

from ..planner import blur
from ..studio.ambient import print_strokes
from ..studio.core import kernel, patch, smooth
from ..studio.ink import InkScene, prepare_ink
from .matting import matte
from .select import find


def enrich(scene, s, regions, fill):
    u = s.unit
    if scene.name == "meteor":
        rng = np.random.default_rng(137)
        scene.fragments = [
            (
                float(t),
                float(rng.normal(0, 29)),
                float(rng.uniform(0.04, 0.17)),
                float(rng.uniform(0.50, 1.37)),
                float(rng.uniform(0.052, 0.155)),
            )
            for t in rng.uniform(0.093, 0.673, 167)
        ]
        scene.info["sparks"] = len(scene.fragments)
    elif scene.name == "printed-ribbon":
        # Ink on a flexible strip follows the strip; nearby architecture stays fixed.
        scene.shadow = blur(scene.rgba[:, :, 3], max(1, 6 * u))
        scene.amp *= 1 + 0.14 * scene.tips.clip(0, 1)
    elif scene.name == "viscous-fabric":
        matches = find(regions, "droplet flag drop drip ink fabric cloth")
        if matches and max(np.mean(part.mask[scene.matte > 0]) for part in matches) > 0.74:
            # Preserve filament widths measured from the original color, not a coarse silhouette.
            scene.plate, scene.rgba = matte(s.image, scene.matte, fill)
            scene.billow = 1 - smooth(scene.lag, 0, 0.24)
            scene.info["layer"] = "ink"
    elif scene.name == "wind-hair":
        hair = find(regions, "hair braid ponytail")
        if hair:
            region = max(hair, key=lambda r: np.mean(r.mask[scene.matte > 0]))
            mask = region.mask
            overlap = np.mean(mask[scene.matte > 0])
            if overlap > 0.44 and mask.mean() < 0.56:
                # Pixel mattes tend to omit bright thin strands. Use the matte as
                # a support for the warp, not a binary scissor across individual locks.
                distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
                field = 1 - smooth(distance, 16 * u, 54 * u)
                scene.strands *= field * 1.13
                scene.pose *= 0.8 + 0.2 * field
                lights = (
                    (s.image.min(2) > 210) & (s.depth < 0.17)
                    if s.depth is not None
                    else np.zeros_like(mask, dtype=bool)
                )
                lights &= scene.guard < 0.2
                lamps = cv2.morphologyEx(np.uint8(lights), cv2.MORPH_OPEN, kernel(max(1, 2.5 * u)))
                visible = cv2.distanceTransform(1 - lamps, cv2.DIST_L2, 5)
                pin = smooth(visible, 0, 22 * u)
                scene.clearance *= 0.19 + 0.81 * pin
                scene.guard = np.maximum(scene.guard, 1 - smooth(visible, 0, 4.5 * u))
                scene.info["layer"] = "strand-support"
                scene.extra.update(foreground=field, bulbs=lamps)
    elif scene.name == "buoyancy":
        for door in find(regions, "window doorway door frame"):
            if 0.015 < door.mask.mean() < 0.51:
                stable = blur(door.mask.astype(np.float32), max(1, 4 * u))
                # Keep straight edges stable, including their antialiased footprint.
                distance = cv2.distanceTransform(1 - door.mask, cv2.DIST_L2, 5)
                visibility = smooth(distance, 3 * u, 23 * u)
                scene.strengths *= patch(scene.strengths.shape[::-1], visibility)
                scene.extra["anchored"] = stable
        subjects = find(regions, "diver swimmer person man woman body figure")
        for item in subjects:
            mask = item.mask
            # The coarse mask may omit an arm against dark water. A hard cut
            # would keep that arm on the background. Retain the continuous
            # pose field unless both silhouettes agree on the full extent.
            overlap = np.count_nonzero(mask & scene.matte) / max(1, np.count_nonzero(mask | scene.matte))
            if overlap >= 0.85:
                scene.plate, scene.source = matte(scene.source, mask, fill)
                scene.cutout = mask
                scene.info["layer"] = "floater"
                break
    return scene


def dripping_paint(s, regions, strength, fill):
    # Ink can hang from bare paint. The fabric gate would discard those drips.
    for candidate in find(regions, "dripping drop drips drip liquid slime paint"):
        if s.peak("drop") < 0.08:
            continue
        shape = None
        thin = candidate.mask.mean() < 0.045
        if thin:
            # The matte may describe only the tails. Recover their *own* parent
            # pigment from an adjacent region, then require two long filaments
            # passing through those tails.
            contact = cv2.dilate(candidate.mask, kernel(7 * s.unit))
            for body in regions:
                if body is candidate or not 0.025 < body.mask.mean() < 0.65:
                    continue
                if not np.any(contact & body.mask):
                    continue
                shape = prepare_ink(s.image, body.mask, thin=True)
                if shape is not None:
                    _, root, strands = shape
                    if sum(contact[root, round(t.x)] > 0 for t in strands) >= 2:
                        break
                    shape = None
        else:
            shape = prepare_ink(s.image, candidate.mask)
        if shape is None:
            continue
        scene = InkScene(s.image, strength, s.guard, shape)
        scene.plate, scene.rgba = matte(s.image, scene.matte, fill)
        # A brush stroke stays on the paper while its loose ends gather pigment.
        scene.envelope *= 0.065 + 0.26 * smooth(scene.lag, 0, 0.57)
        if thin:
            scene.envelope *= smooth(scene.lag, 0, 0.19)
            # A falling drop can pass behind the strokes of a title.
            # An OCR rectangle would erase it even in the open gaps.
            scene.guard = print_strokes(s)
            # A nearly white sheet can still have ruled lines. At a narrow
            # opening the same scanline is more informative than a flat color.
            y = scene.root
            l, _, span, _ = cv2.boundingRect(scene.matte[y:])
            margin = max(3, round(8 * s.unit))
            left, right = l - margin, l + span + margin
            if left >= margin and right + margin <= s.grid[0]:
                stripe = np.s_[y:, left:right]
                a = np.median(s.image[y:, left - margin : left], axis=1)
                b = np.median(s.image[y:, right : right + margin], axis=1)
                mix = np.linspace(0, 1, right - left, dtype=np.float32)[None, :, None]
                paper = a[:, None, :] * (1 - mix) + b[:, None, :] * mix
                alpha = scene.rgba[stripe][:, :, 3:]
                # Side samples can intersect an unrelated word. Only bridge
                # scanlines where the two sides agree and ink is present.
                consistent = np.max(np.abs(a - b), axis=1) < 22
                local = (alpha[..., 0] > 0) & consistent[:, None]
                scene.plate[stripe][local] = paper[local]
                scene.rgba[stripe][local, :3] = (s.image[stripe] - (1 - alpha) * paper)[local]
            # Stop a strand at the edge of a wall or table rather than bending
            # the horizontal line with the paint.
            for support in find(regions, "floor table ledge"):
                _, top, _, _ = cv2.boundingRect(support.mask)
                if top > scene.root:
                    scene.guard = np.maximum(scene.guard, smooth(scene.y, top - 4 * s.unit, top))
                    for stroke in scene.parts:
                        # Reserve room between the neck and the impact point so
                        # the detached tip is visible before hitting the ledge.
                        if stroke.release is not None:
                            stroke.length = min(stroke.length, max(3, round((top - scene.root) * 0.62)))
        scene.control[: scene.root] *= 0.08
        scene.info["layer"] = "paint"
        scene.name = "wet-paint"
        return scene
    return None
