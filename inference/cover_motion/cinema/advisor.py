"""Offer a local edit when the global and patch predictions support changing the first plan."""

import numpy as np

from ..controls import Guide
from ..inputs import CONCEPTS
from . import affinity, anchor
from .guidance import priority
from .roles import POINTS

FILE = "proposal-v1.npy"
WIDTH = 16 + len(CONCEPTS)
LIGHT = {
    "light-sweep", "ink-light", "interior-light", "forest-light", "local-light",
    "relief-light", "radial-light", "sky-glow", "paper-motion", "atmosphere",
    "floating-lights", "window-light", "street-lights",
}
MOTION = {"local-wind", "local-flow", "air-current", "moving-mist"}


def summary(points, concepts):
    """Combine peak and average support for each motion with global scene scores."""
    flat = points[:-1].reshape(len(POINTS) - 1, -1)
    n = min(flat.shape[1], 12)
    top = np.partition(flat, -n, axis=1)[:, -n:].mean(1)
    return np.r_[top, flat.mean(1), concepts - concepts.mean()]


def supported_plants(evidence):
    plants = np.maximum.reduce([evidence.actors[k] for k in ("leaf", "tree", "flower")])
    joint = np.sqrt(plants * evidence.points[POINTS.index("wind")]).ravel()
    n = min(12, joint.size)
    return np.partition(joint, -n)[-n:].mean() >= 0.40


def choose(name, evidence, scores, local):
    """Require two sources of evidence before replacing a visible motion."""
    if name in LIGHT:
        i = int(scores[:5].argmax())
        tag = POINTS[i]
        # A flow field over a graphic often moves the typography with it.
        if tag == "flow" or scores[8] < 0.50 or scores[i] < 0.20:
            return ""
        if scores[8] < 2 / 3 and (local[tag] < 0.30 or scores[i] < max(scores[5:8])):
            return ""
        return tag
    if name in MOTION:
        if scores[8] >= 0.43 or scores[5] <= 0.33 or local["light"] <= 0.35:
            return ""
        if scores[5] <= max(scores[6], scores[7], scores[:5].max()):
            return ""
        # Do not replace wind on vegetation without a recognizable light source.
        if name == "local-wind" and supported_plants(evidence) and evidence.actors["light"].max() < 0.70:
            return ""
        return "light"
    return ""


class Advisor:
    def __init__(self, folder):
        weights = np.load(folder / FILE, allow_pickle=False)
        if (
            not isinstance(weights, np.ndarray)
            or weights.shape != (WIDTH + 1, 9)
            or weights.dtype != np.float32
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Expected finite motion proposal weights")
        self.matrix, self.bias = weights[:-1], weights[-1]
        self.location = affinity.load_weights(folder / anchor.FILE, anchor.WIDTH)
        self.relation = affinity.load_weights(folder / affinity.FILE)

    def __call__(self, scene, rgb, prior, maps, text, evidence):
        if "secondary" in scene.info or scene.name not in LIGHT | MOTION:
            return scene
        if evidence.points is None or not evidence.concepts:
            return scene
        concepts = np.float32([evidence.concepts[k] for k in CONCEPTS])
        values = summary(evidence.points, concepts)
        logits = values @ self.matrix + self.bias
        scores = 1 / (1 + np.exp(-np.clip(logits, -35, 35)))
        local = priority(evidence.points)
        tag = choose(scene.name, evidence, scores, local)
        if not tag:
            return scene

        visual = anchor.appearance(rgb, evidence.points.shape[1:])
        xy = anchor.position(evidence.points, text, tag, visual, self.location)
        guide = Guide(tag, 100, 0, (("pick", 15, (tuple(xy),)),))
        alternative = guide.compose(
            rgb, prior, maps, text, evidence, scene.strength, None, affinity=self.relation
        )
        active = np.mean(alternative.control > 0.16)
        if active < (0.004 if tag == "light" else 0.015) or (tag != "light" and active > 0.63):
            return scene

        # Keep the original prediction metadata, without attributing a machine
        # suggestion to a user brush stroke.
        alternative.info = {
            k: scene.info[k]
            for k in ("initial", "advice", "regions", "axis_confident_fraction", "context", "cues")
            if k in scene.info
        }
        alternative.info.update(
            prior=scene.name, requested=tag, proposal=xy, point_scores=local, required=float(scores[8])
        )
        return alternative
