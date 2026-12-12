"""Expand a user-selected point using relationships between predicted patches."""

import cv2
import numpy as np

from ..inputs import CONCEPTS, SURFACES
from ..studio.core import patch, smooth
from .roles import DETAILS, POINTS, ROLES

FILE = "affinity-v1.npy"


def channels(grid):
    values = np.ascontiguousarray(grid.reshape(len(grid), -1).T, dtype=np.float32)
    centered = values - values.mean(0)

    def norm(v):
        return v / np.maximum(1e-6, np.linalg.norm(v, axis=1, keepdims=True))

    relative = centered / (values.std(0) + 0.05)
    return values, norm(values), norm(centered), norm(relative)


def features(banks, q, m, tag, size):
    """Compare selected (q) and destination (m) patches in the same image."""
    h, w = size
    dy = np.abs(m // w - q // w) / h
    dx = np.abs(m % w - q % w) / w
    r = np.hypot(dx, dy)
    points = banks[0][0]
    p, seed = points[m, tag], points[q, tag]
    columns = [
        dx, dy, r, r * r, dx * dy,
        seed, p, seed * p, np.maximum(p, seed), np.minimum(p, seed),
        points[m, -1], points[m].max(1), points[m, :5].sum(1),
        (points[m].argmax(1) == tag).astype(float),
        np.log(p.clip(1e-5)), np.log(points[m, -1].clip(1e-5)),
    ]
    for raw, *representations in banks:
        d = abs(raw[m] - raw[q])
        columns.extend((d.mean(1), d.max(1), np.linalg.norm(d, axis=1)))
        columns.extend((v[m] * v[q]).sum(1) for v in representations)
    return np.column_stack(columns)


def grids(e):
    if e.points is None or e.response is None or not e.actors or not e.details or not e.surfaces:
        raise ValueError("Point selection requires a full Student model with motion points")
    h, w = e.points.shape[1:]
    return (
        e.points,
        np.stack([e.actors[k] for k in ROLES]),
        np.clip(np.stack([e.details[k] for k in DETAILS]) * 0.15, -1, 2),
        np.stack([e.surfaces[k] for k in SURFACES]),
        cv2.resize(e.response.transpose(1, 2, 0), (w, h)).transpose(2, 0, 1),
    )


def load_weights(path, size=47):
    weights = np.load(path, allow_pickle=False)
    if not isinstance(weights, np.ndarray) or weights.shape != (size,) or weights.dtype != np.float32 or not np.isfinite(weights).all():
        raise ValueError(f"Expected {size} finite float32 coefficients")
    return weights


def seed(points, text, action):
    """Prefer a neighborhood that agrees on the action over one isolated peak."""
    v = points[POINTS.index(action)]
    h, w = v.shape
    blocked = cv2.resize(text, (w, h), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(v, (0, 0), max(0.6, min(h, w) / 30), borderType=cv2.BORDER_CONSTANT)
    score = (0.30 * v + 0.70 * blurred) * (1 - blocked.clip(0, 1))
    y, x = np.unravel_index(score.argmax(), score.shape)
    return [int((x + 0.5) * 1000 / w), int((y + 0.5) * 1000 / h)]


def suggestions(data, rgb=None, model=None):
    """Offer an editable position for each supported effect, in brush coordinates."""
    with np.load(data, allow_pickle=False) as stored:
        points = stored["arr_0"]
        text = stored["text"].astype(np.float32)
    if model is None:
        return {action: seed(points, text, action) for action in POINTS[:7]}

    from .anchor import WIDTH, appearance, position

    weights = load_weights(model, WIDTH)
    visual = appearance(rgb, points.shape[1:])
    return {action: position(points, text, action, visual, weights) for action in POINTS[:7]}


def locate(layers, weights, action, seeds):
    h, w = layers[0].shape[1:]
    tag = POINTS.index(action)
    selected = {min(h - 1, y * h // 1000) * w + min(w - 1, x * w // 1000) for x, y in seeds}
    banks = [channels(v) for v in layers]
    m = np.arange(h * w)
    probabilities = np.zeros(h * w, np.float32)
    for seed in sorted(selected):
        design = features(banks, np.full_like(m, seed), m, tag, (h, w))
        logits = np.clip(design @ weights[:-1] + weights[-1], -30, 30)
        probabilities = np.maximum(probabilities, np.float32(1 / (1 + np.exp(-logits))))
        probabilities[seed] = 1
    return probabilities.reshape(h, w)


def area(rgb, score, manual, guard):
    from .guidance import refine

    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    field = refine(gray, patch((w, h), score), 0.015 * min(h, w))
    selected = smooth(field, 0.43, 0.82) * (1 - guard)
    return np.maximum(manual, selected)


def save_selection(path, evidence, text):
    """Keep the small, private patch grids. The full encoder need not run on each click."""
    fields = {"text": text.astype(np.uint8)}
    if evidence.concepts:
        fields["concepts"] = np.float32([evidence.concepts[k] for k in CONCEPTS])
    np.savez_compressed(path, *grids(evidence), **fields)


def preview(rgb, guide, data, weights):
    """Return an overlay of the same suggested support used in the final render."""
    from ..planner import blur
    from ..studio.core import soft_guard

    with np.load(data, allow_pickle=False) as stored:
        layers = [stored[f"arr_{i}"] for i in range(5)]
        text = stored["text"].astype(np.float32)
    if text.shape != rgb.shape[:2] or not guide.picks:
        raise ValueError("Selection data does not match this image")
    manual, fixed = guide.masks(text.shape)
    unit = min(text.shape) / 640
    guard = soft_guard(text, unit)
    score = locate(layers, weights, guide.action, guide.picks)
    power = area(rgb, score, manual, guard)
    protect = np.maximum(fixed, blur(fixed, max(0.8, min(fixed.shape) / 100)))
    alpha = power * (1 - np.maximum(guard, protect))
    overlay = np.empty((*text.shape, 4), dtype=np.uint8)
    overlay[:, :, :3] = [205, 230, 38]
    overlay[:, :, 3] = np.rint(158 * alpha.clip(0, 1))
    ok, image = cv2.imencode(".png", overlay)
    if not ok:
        raise ValueError("Could not create the selection preview")
    return image.tobytes()
