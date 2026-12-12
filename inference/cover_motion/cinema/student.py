"""Use shared image features to propose motion without the external vision model."""

import cv2
import numpy as np

from ..planner import isolate
from ..studio.core import biggest, kernel, patch
from ..studio.ink import prepare_ink
from .director import compose
from .graphics import circle_evidence
from .grounding import Region, Suggestion
from .matting import Inpaint
from .roles import DETAILS, ROLES
from .vision import CHOICES


def motion_hint(scores):
    """Abstain below the threshold selected on held-out teacher votes."""
    if (
        scores is None
        or scores.shape != (len(CHOICES),)
        or not np.isfinite(scores).all()
        or np.min(scores) < 0
        or not np.isclose(scores.sum(), 1, atol=1e-4)
    ):
        raise ValueError("Expected normalized motion choice scores")
    top = scores.argsort()[::-1][:3]
    return {
        "source": "student",
        "motion": CHOICES[top[0]] if scores[top[0]] >= 0.75 else "",
        "choices": [CHOICES[i] for i in top],
        "weights": [round(float(scores[i]), 4) for i in top],
    }


# A mask is a proposal, not an instruction to cut. Keep the material,
# potential operation, and whole-picture recommendation separate.
PROPOSALS = {
    "water": ("water", "ripple", "water"),
    "sky": ("sky", "drift", "air"),
    "cloud": ("cloud", "drift", "air"),
    "tree": ("tree", "sway", "foliage"),
    "leaf": ("foliage", "sway", "foliage"),
    "flower": ("flower", "sway", "foliage"),
    "hair": ("hair", "flutter", "cloth"),
    "cloth": ("cloth", "flutter", "cloth"),
    "person": ("person", "protect", "life"),
    "face": ("face", "protect", "life"),
    "animal": ("animal", "protect", "life"),
    "hard": ("structure", "protect", ""),
    "light": ("light", "glow", "lamp"),
    "fire": ("flame", "flicker", "flame"),
    "circle": ("circle", "glow", "spin"),
    "line": ("line", "glint", "print"),
}


def actor_masks(actors):
    shape = actors[ROLES[0]].shape
    if (
        len(shape) != 2
        or min(shape) < 1
        or any(
            field.shape != shape or not np.isfinite(field).all() or field.min() < 0 or field.max() > 1
            for field in actors.values()
        )
    ):
        raise ValueError("Expected matching finite actor masks in [0,1]")


def proposal(label, action, mask, weight):
    h, w = mask.shape
    x, y, b, d = cv2.boundingRect(mask)
    box = (x / w, y / h, (x + b) / w, (y + d) / h)
    return Region(Suggestion(label, box, action), mask, float(weight))


def paint_parts(image):
    # Color is only a seed. The ink renderer measures a common support
    # and two or more long filaments before accepting the proposal.
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    pigment = biggest((hsv[:, :, 1] > 32) & (hsv[:, :, 2] > 52))
    if not 0.012 < pigment.mean() < 0.58:
        return []
    form = prepare_ink(image, pigment, thin=True)
    if not form:
        return []
    mask, root, _ = form
    tips = mask.copy()
    tips[:root] = 0
    if tips.mean() < 0.045:
        return [proposal("ink drops", "fall", tips, 1), proposal("pigment", "protect", pigment, 1)]
    return [proposal("dripping paint", "flow", pigment, 1)]


def vertical_flame(image, light, heat, text):
    # Photographic flames can be too dim for the outdoor fire detector.
    # Require an isolated, warm, upright core inside the learned emission.
    h, w = image.shape[:2]
    tone = image.astype(np.float32)
    intensity = tone.mean(2)
    support = patch((w, h), light)
    warm = (tone[:, :, 0] - tone[:, :, 2] > 25) & (intensity > 100) & (support > 0.29) & (text < 0.1)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(warm.astype(np.uint8))
    for i in np.argsort(-stats[1:, 4]) + 1:
        x, y, a, b, area = stats[i]
        if not (
            0.032 * h < b < 0.29 * h
            and b > 1.95 * a
            and 0.0005 < area / (w * h) < 0.026
            and area > 0.44 * a * b
        ):
            continue
        if x < 2 * a or x + 3 * a > w or y < a or y + b + a >= h:
            continue
        mask = labels == i
        band = intensity[y : y + b, x - a : x + 2 * a]
        edge = np.hstack([band[:, : a // 2 + 1], band[:, -(a // 2 + 1) :]])
        if np.median(intensity[mask]) - np.median(edge) < 50:
            continue
        if heat[mask].mean() < 0.20:
            continue
        return proposal("vertical flame", "flicker", np.uint8(mask), float(support[mask].max()))
    return None


def signal(field):
    n = min(5, field.size)
    return float(np.partition(field.ravel(), -n)[-n:].mean())


def component_at(mask, score):
    """Focus on the connected shape with the strongest support from a specific part."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return mask
    support = np.bincount(labels.ravel(), weights=np.clip(score, 0, None).ravel(), minlength=n)
    support[0] = 0
    # Reject isolated hot pixels, but allow a small subject next to a large planet.
    support /= np.sqrt(stats[:, 4].clip(1))
    return np.uint8(labels == int(np.argmax(support))) if np.max(support) > 0 else mask


def on_paper(image, mask):
    sampled = image[::6, ::6].astype(np.float32)
    tone = np.median(sampled, axis=(0, 1)).astype(np.float32)
    if np.mean(abs(sampled - tone).max(2) < 20) < 0.64:
        return mask
    solid = np.uint8(abs(image - tone).max(2) > 17)
    shape = component_at(solid, mask)
    overlap = np.count_nonzero(shape & mask) / max(1, np.count_nonzero(shape | mask))
    return shape if overlap > 0.77 else mask


def wing_surface(whole, score, level):
    """Relax support beyond the wing centroid, retaining its narrow socket."""
    seed = biggest((score > (2 / 3) * level) & (whole > 0))
    rest = (whole > 0) & (score < 0.38 * level)
    if not rest.any() or not seed.any():
        return seed
    ry, rx = np.mean(np.argwhere(rest), axis=0)
    y, x = np.mean(np.argwhere(seed), axis=0)
    axis = (x - rx, y - ry)
    dy, dx = np.ogrid[: whole.shape[0], : whole.shape[1]]
    beyond = (dx - x) * axis[0] + (dy - y) * axis[1] > 0
    tips = beyond & (score > 0.30 * level) & (whole > 0)
    return biggest((seed > 0) | tips)


def appendage_parts(image, mask, details, weight):
    h, w = mask.shape
    wing = details["wing"]
    if signal(wing) > 7.5 and signal(details["bird"]) > 5.0:
        score = patch((w, h), wing)
        whole = on_paper(image, component_at(mask, score))
        piece = wing_surface(whole, score, signal(wing))
        share = piece.sum() / max(int(whole.sum()), 1)
        if 0.09 < share < 0.66:
            return [proposal("bird", "float", whole, weight), proposal("wing", "flutter", piece, weight)]
    fish = details["fish"]
    if signal(fish) > 8:
        shape = component_at(mask, patch((w, h), fish))
        _, _, width, height = cv2.boundingRect(shape)
        if 0.012 < shape.mean() < 0.27 and width > 1.5 * height:
            return [proposal("swimming fish", "float", shape, weight)]
    return []


def neon_region(image, raw, score, weight):
    h, w = image.shape[:2]
    peak = signal(score)
    field = patch((w, h), score)
    # Include the halo of the sign. For near-white walls its contour can
    # have *lower* chroma than the material that carries the light.
    value = image.max(2)
    body = np.uint8((field > 0.36 * peak) & (value > 138))
    size = max(1, round(min(w, h) * 0.013))
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, kernel(size))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(body)
    shared = np.bincount(labels.ravel(), weights=raw.ravel(), minlength=count)
    accept = (shared > max(4, 0.025 * raw.sum())) & (stats[:, 4] > 0.001 * w * h)
    accept[0] = False
    shape = np.uint8(accept[labels])
    if not 0.004 < shape.mean() < 0.49:
        return None
    return proposal("neon light", "glow", shape, weight)


def proposal_regions(image, evidence, intent, text):
    actors = evidence.actors
    if not actors:
        return []
    if set(actors) != set(ROLES):
        raise ValueError("Expected all actor masks")
    actor_masks(actors)
    details = evidence.details
    if details and (
        set(details) != set(DETAILS)
        or any(
            field.shape != actors["move"].shape or not np.isfinite(field).all() for field in details.values()
        )
    ):
        raise ValueError("Expected matching finite part responses")
    h, w = image.shape[:2]
    candidates = []
    context = evidence.concepts
    top = max(context.values(), default=0.0)

    def supports(*names):
        return max(context.get(name, -40) for name in names) > max(top - 2.4, -10)

    if supports("drop"):
        candidates.extend(paint_parts(image))
    flame = evidence.surfaces.get("flame")
    if flame is not None and flame.max() > 0.28 and supports("light", "fire", "glow"):
        light = actors["light"]
        if details and signal(details["flame"]) > 7:
            # A small flame can be lost in a more general light detector.
            light = np.maximum(light, np.clip((details["flame"] - 2) / 7, 0, 1))
        core = vertical_flame(image, light, patch((w, h), flame), text)
        if core is not None:
            candidates.append(core)
    if details and signal(details["boat"]) > 9 and signal(actors["water"]) > 0.62:
        score = patch((w, h), details["boat"])
        vessel = biggest(score > 0.58 * signal(details["boat"]))
        if 0.002 < vessel.mean() < 0.2:
            candidates.append(proposal("boat", "float", vessel, signal(actors["water"])))
    for role, (label, action, hint) in PROPOSALS.items():
        p = actors[role]
        weight = signal(p)
        matches = bool(intent and intent == hint)
        corroborated = (
            role == "person"
            and supports("submerged", "figure")
            or role == "hard"
            and supports("submerged", "building")
            or role == "tree"
            and supports("forest")
            or role == "light"
            and supports("light", "glow")
        )
        if weight < (0.60 if matches else 0.65 if corroborated else 0.78):
            continue
        mask = np.uint8(patch((w, h), p) > max(0.38, 0.59 * weight))
        if not 0.002 < mask.mean() < 0.90:
            continue
        if role in ("hair", "person", "animal", "cloth", "flower"):
            detailed = isolate(image, p, wide=True)
            if detailed is not None:
                overlap = np.sum(mask & detailed) / max(1, np.sum(mask | detailed))
                if overlap > 0.45:
                    mask = detailed
                elif role in ("cloth", "flower"):
                    continue
            elif role in ("cloth", "flower"):
                continue
        if role == "animal" and details:
            subparts = appendage_parts(image, mask, details, weight)
            if subparts:
                candidates.extend(subparts)
                continue
        # Avoid detaching an approximate leaf mask as a single cutout.
        if role in ("leaf", "tree"):
            label = "tree canopy"
        if role == "hard" and supports("submerged") and mask[: h // 2].sum() > 0.93 * mask.sum():
            label = "frame"
        if role == "light" and (matches or supports("glow")) and not supports("figure", "face"):
            label = "lamp"
            if details and signal(details["neon"]) > 5.6:
                lamp = neon_region(image, mask, details["neon"], weight)
                if lamp is not None:
                    candidates.append(lamp)
                    continue
        if matches and role == "circle":
            for support, cx, cy, r, count in circle_evidence(image):
                if support < 0.90 or count >= 4 or r < 0.10 * min(w, h):
                    continue
                # Lettering and surface reflections fragment a disc mask.
                # Use the measured outer rim when it agrees with the patches.
                disk = cv2.circle(np.zeros_like(mask), (round(cx), round(cy)), round(r), 1, -1)
                if (mask & disk).sum() > 0.48 * mask.sum():
                    mask = disk
                    label = "disc"
                    break
        candidates.append(proposal(label, action, mask, weight))
    return sorted(candidates, key=lambda r: -r.quality)[:6]


def build_student(image, prediction, materials, text, strength, evidence):
    advice = motion_hint(evidence.choices)
    parts = proposal_regions(image, evidence, advice["motion"], text)
    return compose(image, prediction, materials, text, strength, evidence, parts, Inpaint(), advice=advice)
