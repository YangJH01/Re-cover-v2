import re

import cv2
import numpy as np

from ..studio.core import kernel
from .objects import AnimalScene, FoldedWing, ObjectScene, folded_span, union

# These words describe support and material, not an artist or an album.
RIGID = frozenset(
    [
        "structure",
        "building",
        "tower",
        "chimney",
        "stack",
        "house",
        "frame",
        "window",
        "roof",
        "door",
        "bridge",
        "ground",
        "floor",
        "street",
        "sign",
        "skyline",
        "chair",
        "furniture",
        "road",
        "railing",
        "dock",
        "pier",
        "cliff",
        "mountain",
        "rock",
        "stone",
        "concrete",
        "hill",
        "pole",
        "post",
        "pillar",
        "vehicle",
        "statue",
        "wall",
    ]
)
LIQUID = frozenset(
    [
        "water",
        "sea",
        "lake",
        "ocean",
        "wave",
        "waves",
        "ripple",
        "surf",
        "pond",
        "river",
        "tide",
        "stream",
        "pool",
    ]
)


def words(r):
    terms = re.findall(r"[a-z]+", r.label)
    return set(terms) | {w[:-1] for w in terms if w.endswith("s") and len(w) > 3}


def has(r, match):
    return not words(r).isdisjoint(match.split())


def rigid(r):
    return not words(r).isdisjoint(RIGID) and not has(r, "smoke cloud reflection glass haze steam")


def find(parts, query):
    return [r for r in parts if has(r, query)]


def animal_scene(s, parts, strength):
    body = find(parts, "animal") if getattr(s, "student", False) else []
    portrait = body and find(parts, "ear") and s.peak("face") > 0.45
    if s.score("animal") < 0.46 and not portrait:
        return None
    eyes = [r for r in find(parts, "eye") if r.quality > 0.69 and 0.0005 < r.mask.mean() < 0.065]
    ears = [
        r
        for r in find(parts, "ear")
        if r.quality > 0.67 and 0.002 < r.mask.mean() < 0.21 and r.action != "protect"
    ]
    if eyes and (ears or any(e.action == "glow" for e in eyes)):
        return AnimalScene(s, strength, eyes[:2], ears[:2], body)
    return None


def object_scene(s, parts, strength, fill):
    """Select independent parts before considering a whole silhouette."""
    h, w = s.image.shape[:2]
    useful = [r for r in parts if r.quality > 0.60 and 0.0004 < r.mask.mean() < 0.75 and not rigid(r)]
    moving = [r for r in useful if r.action != "protect"]

    def free(r):
        x, y, a, b = cv2.boundingRect(r.mask)
        return min(x, y, w - x - a, h - y - b) > 6 * s.unit

    def group(name, regions, **kw):
        if not regions:
            return None
        mask = union(regions)
        if mask.mean() > 0.82 or mask.sum() < 30 or s.guard[mask > 0].mean() > 0.44:
            return None
        return ObjectScene(s, strength, name, regions, fill, **kw)

    bird = find(useful, "bird hummingbird butterfly sparrow gull eagle dove insect heron")
    wing = find(useful, "wing")
    if bird and wing:
        body = [r for r in bird if not has(r, "wing")]
        # Rays painted like feathers can activate both a wing and its surrounding
        # haze. Cutting out a luminous silhouette leaves a second copy behind.
        clouds = find(parts, "cloud haze glow")
        if body and clouds and s.score("light", "glow") > 0.65 and s.score("animal") < 0.10:
            shape = union(body)
            if np.sum(shape & union(clouds)) > 0.70 * shape.sum():
                return None
        if body and free(wing[0]) and any(free(r) for r in body):
            near = cv2.dilate(wing[0].mask, kernel(10 * s.unit))
            if np.any(near & union(body)):
                shape = wing[0].mask
                # A downward folded wing under the shoulder need not be
                # spread in flight. Keep the feet on the perch.
                whole = union(body)
                _, top, span, height = cv2.boundingRect(whole)
                _, start, _, depth = cv2.boundingRect(shape)
                if (
                    span < 1.55 * height
                    and start > top + 0.1 * height
                    and start + depth > top + 0.90 * height
                    and s.peak("foliage") > 0.20
                ):
                    return group("perched", body)
                if folded_span(whole & (1 - shape), shape) and s.guard[shape > 0].mean() < 0.12:
                    return FoldedWing(s, strength, shape)
                return group(
                    "hover",
                    bird + [r for r in wing if all(r is not b for b in bird)],
                    wing=wing[0],
                )

    swimmers = find(moving, "whale fish dolphin shark ray koi")
    if swimmers and free(swimmers[0]) and swimmers[0].mask.mean() > 0.005:
        return group("swim", [swimmers[0]])
    balloons = [r for r in moving if has(r, "balloon kite") and not has(r, "string rope cord") and free(r)]
    if balloons:
        attached = find(useful, "string rope thread tag cord basket")
        return group("buoyant", balloons + attached)

    thin = find(moving, "tail trunk tassel pendulum")
    for item in thin:
        _, _, a, b = cv2.boundingRect(item.mask)
        if b > 1.65 * a and b > 0.06 * h and not has(item, "tree") and s.guard[item.mask > 0].mean() < 0.08:
            return group("pendulum", [item])

    hand = [r for r in moving if has(r, "hand palm") and not has(r, "tree frond leaf leaves palmleaf plant")]
    arms = find(parts, "arm forearm wrist sleeve person body torso silhouette figure")
    attached = bool(hand and arms and np.any(cv2.dilate(union(hand), kernel(6 * s.unit)) & union(arms)))
    if hand and not attached and all(free(r) and r.action == "float" for r in hand):
        return group("suspended-object", hand)
    if not attached and len(hand) == 1 and not free(hand[0]) and hand[0].mask.mean() > 0.07:
        return group("palm", hand)

    petals = [
        r
        for r in moving
        if has(r, "flower petal leaf leaves foliage stem plant blossom bouquet frond")
        and r.mask.mean() > 0.006
    ]
    if (
        s.intent == "foliage"
        and not petals
        and not find(parts, "leaf leaves foliage branch branches frond flower forest")
    ):
        plants = [
            p
            for p in find(moving, "tree sapling")
            if not has(p, "canopy") and free(p) and 0.004 < p.mask.mean() < 0.20
        ]
        if len(plants) == 1:
            _, _, tw, th = cv2.boundingRect(plants[0].mask)
            if th > 1.6 * tw:
                return group("stem", plants)
    # Several overlapping masks can describe parts of one cropped plant.
    # Check which edges they actually touch before choosing a pivot.
    edges = set()
    for r in petals:
        x, y, a, b = cv2.boundingRect(r.mask)
        edges.update(i for i, d in enumerate((x, y, w - x - a, h - y - b)) if d <= 6 * s.unit)
    if (
        petals
        and len(edges) < 2
        and (s.score("circle", "sphere") < 0.52 or find(petals, "frond"))
        and (s.score("petals", "leaves") > 0.32 or s.peak("foliage") > 0.21)
        and s.score("forest") < 0.42
        and np.mean(union(petals)) > 0.007
    ):
        return group("stem", petals)

    # A detached element needs a clear surround to translate without clipping.
    floating = [
        r
        for r in moving
        if r.action == "float"
        and 0.012 < r.mask.mean() < 0.41
        and free(r)
        and has(
            r,
            "feather balloon cup teacup sphere lantern island planet bottle umbrella paper boat leaf ship orb heart fruit apple pear banana lemon orange",
        )
    ]
    # An isolated translation breaks repeated motifs, especially if one also
    # forms part of a word. Keep the full pattern for the lighting pass.
    if len(floating) > 1 and any(
        words(other) & words(floating[0]) and not np.any(other.mask & floating[0].mask)
        for other in floating[1:]
    ):
        return None
    if floating:
        return group("suspended-object", floating[:1])
    return None
