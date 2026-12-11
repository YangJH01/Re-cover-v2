"""Composite static regions of a reference image onto RGB video frames."""

import math

import cv2
import numpy as np

from inference.looping import normalize_frames_uint8


def build_static_mask(
    width: int, height: int,
    boxes: list[list[float]] | tuple[tuple[float, float, float, float], ...] | None = None,
    border_ratio: float = 0.0, feather_px: int = 8,
) -> np.ndarray:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if not 0.0 <= border_ratio < 0.5:
        raise ValueError("border_ratio must be in [0.0, 0.5)")
    if feather_px < 0:
        raise ValueError("feather_px must be non-negative")

    mask = np.zeros((height, width), dtype=np.float32)
    for box in boxes or ():
        x1, y1, x2, y2 = np.clip(box, 0.0, 1.0)
        if x1 < x2 and y1 < y2:
            mask[int(y1 * height):math.ceil(y2 * height), int(x1 * width):math.ceil(x2 * width)] = 1.0
    if border_ratio > 0:
        bx = max(1, round(width * border_ratio))
        by = max(1, round(height * border_ratio))
        mask[:by] = mask[-by:] = 1.0
        mask[:, :bx] = mask[:, -bx:] = 1.0
    if feather_px > 0 and mask.any():
        k = max(3, (feather_px // 2) * 2 + 1)
        core = cv2.erode(mask, np.ones((k, k), np.uint8), borderType=cv2.BORDER_REPLICATE)
        sigma = feather_px / 2.0
        blurred = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
        mask = np.clip(np.maximum(blurred, core), 0.0, 1.0)
    return mask[..., None]


def apply_static_lock(
    frames, reference_frame: np.ndarray,
    boxes: list[list[float]] | tuple[tuple[float, float, float, float], ...] | None = None,
    border_ratio: float = 0.0, feather_px: int = 8,
) -> np.ndarray:
    frames = normalize_frames_uint8(frames)
    height, width = frames.shape[1:3]
    ref = np.asarray(reference_frame)
    if ref.ndim != 3 or ref.shape[-1] != 3 or not ref.size:
        raise ValueError("reference_frame must be a non-empty RGB image of shape (H, W, 3)")
    ref = normalize_frames_uint8(ref[None])[0]
    if ref.shape[:2] != (height, width):
        shrinking = width < ref.shape[1] or height < ref.shape[0]
        ref = cv2.resize(ref, (width, height), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    if not boxes and border_ratio <= 0:
        return frames.copy()

    mask = build_static_mask(width, height, boxes=boxes, border_ratio=border_ratio, feather_px=feather_px)
    out = mask * ref.astype(np.float32)[None] + (1.0 - mask) * frames.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
