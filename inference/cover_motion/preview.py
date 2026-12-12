"""Temporal supervision derived from frames after a single input image."""

import cv2
import numpy as np


def preview_changes(frames, grid):
    """Return flow length, color step and two sign-free axis components per patch.

    Supply ordered, evenly spaced RGB frames at one preview resolution. grid
    is (width, height) in patches. No later frame is given to the predictor.
    """
    it = iter(frames)
    prev = next(it, None)
    if prev is None or prev.ndim != 3 or prev.shape[2] != 3 or prev.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 frames")
    if min(grid) < 1:
        raise ValueError("Empty patch grid")
    gray = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
    sums = np.zeros((4, *gray.shape), np.float32)
    steps = 0
    for rgb in it:
        if rgb.dtype != np.uint8 or prev.shape != rgb.shape:
            raise ValueError("Preview frames must have matching shapes and uint8 dtype")
        next_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(gray, next_gray, None, 0.5, 3, 13, 3, 5, 1.2, 0)
        x, y = flow.transpose(2, 0, 1)
        radius = np.linalg.norm(flow, axis=2)
        denom = np.maximum(radius, 1e-4)
        sums[0] += radius
        sums[1] += cv2.absdiff(prev, rgb).max(2)
        # (cos 2a, sin 2a) is unchanged when the flow reverses.
        sums[2] += (x * x - y * y) / denom
        sums[3] += 2 * x * y / denom
        prev, gray = rgb, next_gray
        steps += 1
    if not steps:
        raise ValueError("Need at least two frames for temporal labels")
    means = np.stack([cv2.resize(v / steps, grid, interpolation=cv2.INTER_AREA) for v in sums])
    means[2:] /= np.maximum(0.005, means[:1])
    return means


def midranks(change):
    """Relative within each image/channel. Constant planes receive a rank of 0.5."""
    if change.ndim != 3 or not change.size or not np.isfinite(change).all():
        raise ValueError("Expected non-empty finite channel maps")
    scores = []
    for plane in change:
        values = np.sort(plane.ravel())
        lo = np.searchsorted(values, plane, "left")
        hi = np.searchsorted(values, plane, "right")
        scores.append((lo + hi) * (0.5 / values.size))
    return np.asarray(scores, np.float32)
