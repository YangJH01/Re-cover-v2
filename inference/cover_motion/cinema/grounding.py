"""Turn a constrained list of region suggestions into image-aligned mattes."""

import json
import math
from dataclasses import dataclass

import cv2
import numpy as np

ACTIONS = frozenset(
    [
        "sway",
        "flutter",
        "breathe",
        "float",
        "rotate",
        "drift",
        "ripple",
        "flow",
        "fall",
        "flicker",
        "glow",
        "glint",
        "pulse",
        "protect",
    ]
)


@dataclass(frozen=True)
class Suggestion:
    label: str
    box: tuple[float, float, float, float]
    action: str

    def pixels(self, w, h):
        x0, y0, x1, y1 = self.box
        return [x0 * w, y0 * h, x1 * w, y1 * h]


@dataclass
class Region:
    target: Suggestion
    mask: np.ndarray
    quality: float

    @property
    def label(self):
        return self.target.label

    @property
    def action(self):
        return self.target.action


def suggestions(text):
    """Treat all generated text as untrusted data. Only accept recognized operations."""
    if not isinstance(text, str) or len(text) > 8192:
        return []
    start = text.find("[")
    if start < 0:
        return []
    try:
        items, _ = json.JSONDecoder().raw_decode(text[start:])
    except (ValueError, RecursionError):
        return []
    if not isinstance(items, list):
        return []
    targets = []
    for item in items[:6]:
        if not isinstance(item, dict):
            continue
        label = item.get("label")
        box = item.get("bbox_2d")
        action = item.get("action")
        if not isinstance(label, str) or not (1 <= len(label.strip()) <= 64) or not label.isprintable():
            continue
        if not isinstance(box, list) or len(box) != 4 or not isinstance(action, str) or action not in ACTIONS:
            continue
        if not all(type(x) in (int, float) and 0 <= x <= 1000 and math.isfinite(x) for x in box):
            continue
        x, y, b, d = box
        if b - x < 5 or d - y < 5:
            continue
        targets.append(
            Suggestion(
                " ".join(label.lower().split()),
                (x * 0.001, y * 0.001, b * 0.001, d * 0.001),
                action,
            )
        )
    return targets


def select_mask(logits, confidence, target):
    """Prefer a stable, localized mask. The highest IoU prediction can be an empty sliver."""
    h, w = logits.shape[-2:]
    x, y, right, bottom = map(round, target.pixels(w, h))
    area = (right - x) * (bottom - y)
    best = None
    if area <= 0:
        return best
    for raw, score in zip(logits, confidence, strict=True):
        if not np.isfinite(score) or score < 0.34:
            continue
        mask = (raw > 0).astype(np.uint8)
        size = cv2.countNonZero(mask)
        if size < max(14, 0.00007 * w * h):
            continue
        inside = cv2.countNonZero(mask[y:bottom, x:right])
        fit = inside / size
        if fit < 0.49 or inside / area < 0.025:
            continue
        # Measuring the change between two logit contours discounts uncertain fragments.
        stable = np.count_nonzero(raw > 1) / max(1, np.count_nonzero(raw > -1))
        i, j, bh, bv = cv2.boundingRect(mask)
        overlap = max(0, min(i + bh, right) - max(i, x)) * max(0, min(j + bv, bottom) - max(j, y))
        iou = overlap / (area + bh * bv - overlap)
        mass = min(1.0, inside / (0.2 * area))
        value = float(0.47 * score + 0.20 * stable + 0.14 * iou + 0.10 * fit + 0.09 * mass)
        if value >= 0.53 and (best is None or value > best.quality):
            best = Region(target, mask, value)
    return best


class Segmenter:
    """Decode several box prompts against one shared embedding."""

    def __init__(self, path, device):
        from transformers import Sam2Model, Sam2Processor

        self.processor = Sam2Processor.from_pretrained(path, local_files_only=True)
        self.model = (
            Sam2Model.from_pretrained(path, local_files_only=True, use_kernels=False).eval().to(device)
        )
        self.device = device

    def __call__(self, image, targets):
        import torch

        if not targets:
            return []
        w, h = image.size
        boxes = [s.pixels(w, h) for s in targets]
        with torch.inference_mode():
            data = self.processor(images=image, input_boxes=[boxes], return_tensors="pt").to(self.device)
            result = self.model(**data, multimask_output=True)
            masks = self.processor.post_process_masks(
                result.pred_masks.cpu(), data.original_sizes.cpu(), binarize=False
            )[0].numpy()
            scores = result.iou_scores[0].cpu().numpy()
        parts = [select_mask(m, s, t) for m, s, t in zip(masks, scores, targets, strict=True)]
        return [part for part in parts if part is not None]
