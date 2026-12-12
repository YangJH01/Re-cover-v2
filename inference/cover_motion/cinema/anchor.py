"""Rank starting patches for a chosen effect with a shared spatial softmax model."""

import cv2
import numpy as np

from .roles import POINTS

FILE = "anchor-v1.npy"
WIDTH = 38


def appearance(rgb, shape):
    """Reuse the same image statistics for all requested effects."""
    h, w = shape
    img = rgb.astype(np.float32) / 255

    def grid(v):
        return cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA)

    width = max(0.6, min(h, w) / 30)
    color = grid(img)
    gray = color.mean(2)
    fine = grid(np.max(np.abs(img - cv2.blur(img, (5, 5))), axis=2))
    spread = np.sqrt(np.maximum(grid(img ** 2) - color * color, 0).mean(2))
    change = np.max(np.abs(color - cv2.GaussianBlur(color, (0, 0), 1.7 * width)), 2)
    deviation = np.linalg.norm(color - color.mean((0, 1)), axis=2)
    base = [gray, color.max(2) - color.min(2), np.abs(gray - 0.5)]
    bands = []
    for v in (fine, spread, change, deviation):
        log = np.log(v + 0.006)
        centered = (log - log.mean()) / (log.std() + 0.15)
        bands.append((log, centered, cv2.GaussianBlur(centered, (0, 0), width)))
    return base, bands


def features(points, text, action, visual):
    strength = points[POINTS.index(action)]
    h, w = strength.shape
    y, x = np.indices((h, w), np.float32)
    y = np.abs((y + 0.5) / h - 0.5)
    x = np.abs((x + 0.5) / w - 0.5)
    hold = points[-1]
    width = max(0.6, min(h, w) / 30)

    def smooth(v, k=1):
        return cv2.GaussianBlur(v, (0, 0), width * k)

    near = smooth(strength)
    blocked = cv2.resize(text, (w, h), interpolation=cv2.INTER_AREA)
    log = np.log(strength.clip(1e-5))
    values = [
        strength, log, near, np.log(near.clip(1e-5)), smooth(strength, 2.8),
        hold, np.log(hold.clip(1e-5)), smooth(hold), blocked, smooth(blocked),
        x, y, np.hypot(x, y), x * x, y * y, np.maximum(x, y),
        points.max(0), np.sum(points ** 2, 0), log * strength,
    ]
    base, bands = visual
    values.extend(base)
    for raw, centered, local in bands:
        values.extend((raw, centered, local, centered * near))
    return np.stack(values, axis=2).reshape(h * w, WIDTH)


def position(points, text, action, visual, weights):
    # Maximizing a logit and its spatial softmax gives the same patch.
    logits = features(points, text, action, visual) @ weights
    h, w = points.shape[1:]
    y, x = divmod(int(logits.argmax()), w)
    return [int((x + 0.5) * 1000 / w), int((y + 0.5) * 1000 / h)]
