"""Calibrate candidate motions from the Student's existing visual predictions."""

from pathlib import Path

import numpy as np

from ..inputs import CONCEPTS, SURFACES
from .roles import DETAILS, ROLES
from .vision import CHOICES

FAMILIES = ("air", "foliage", "water", "flow", "subject", "spin")
OUTPUTS = (*FAMILIES, "required")
SIZE = len(CHOICES) + 2 * len(ROLES) + len(DETAILS) + 2 * len(SURFACES) + len(CONCEPTS)
FILE = "intent-v1.npy"


def peaks(layers):
    flat = layers.reshape(len(layers), -1)
    n = min(flat.shape[1], 5)
    return np.partition(flat, -n, axis=1)[:, -n:].mean(1)


def features(choices, actors, details, surfaces, concepts):
    """Use a consistent scale across images and preserve small spatial peaks."""
    margin = (concepts - concepts.max()) / 8 + 1
    return np.concatenate(
        [
            np.sqrt(np.maximum(0, choices)),
            peaks(actors),
            actors.mean((1, 2)),
            np.clip(peaks(details) / 10, 0, 1.5),
            peaks(surfaces),
            surfaces.mean((1, 2)),
            np.clip(margin, 0, 1),
        ]
    ).astype(np.float32)


class IntentHead:
    """Independent logistic scores allow several suitable motions on one cover."""

    def __init__(self, path: Path):
        weights = np.load(path, allow_pickle=False)
        if (
            not isinstance(weights, np.ndarray)
            or weights.shape != (SIZE + 1, len(OUTPUTS))
            or weights.dtype != np.float32
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Expected finite Student intent weights")
        self.weights = weights[:-1]
        self.bias = weights[-1]

    def __call__(self, evidence):
        z = features(
            evidence.choices,
            np.stack([evidence.actors[k] for k in ROLES]),
            np.stack([evidence.details[k] for k in DETAILS]),
            np.stack([evidence.surfaces[k] for k in SURFACES]),
            np.float32([evidence.concepts[k] for k in CONCEPTS]),
        )
        if z.shape != (SIZE,) or not np.isfinite(z).all():
            raise ValueError("Expected complete finite Student predictions")
        logits = z @ self.weights + self.bias
        scores = 1 / (1 + np.exp(-np.clip(logits, -35, 35)))
        return dict(zip(OUTPUTS, map(float, scores), strict=True))


def preferred_family(evidence, choice):
    """A learned plan can abstain. Older exports use the teacher's top choice."""
    if evidence.intent:
        family = max(FAMILIES, key=evidence.intent.get)
        cutoff = 0.4 if evidence.intent["required"] >= 0.5 else 0.5
        return family if evidence.intent[family] >= cutoff else ""
    return {
        "foliage": "foliage",
        "air": "air",
        "water": "water",
        "spin": "spin",
        "flow": "flow",
        "life": "subject",
        "float": "subject",
        "cloth": "subject",
    }.get(choice, "")
