"""Map low-resolution learned controls to a periodic, image-aligned motion plan."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SUPPORT_FLOOR = 0.22


def smoothstep(value, low, high):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def peak(a):
    # Ignore isolated hot patches.
    return float(np.percentile(a, 98))


def _sky_detail(image, unit):
    """Suppress double images along thin luminous trails during cross-fades."""
    value = image.max(axis=2).astype(np.float32) / 255
    radius = max(1, round(5 * unit))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    ridge = cv2.morphologyEx(value, cv2.MORPH_TOPHAT, kernel)
    narrow = ((ridge > 0.18) & (value > 0.46)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(narrow)
    keep = (stats[:, 4] > 15 * unit**2) & (stats[:, 2:4].max(axis=1) > 13 * unit)
    keep[0] = False
    margin = round(11 * unit)
    ridge_mask = cv2.dilate(keep[labels].astype(np.float32), np.ones((margin * 2 + 1,) * 2, np.uint8))
    return blur(ridge_mask, max(2, unit * 6))


class TextGuard:
    """Local word detection. No OCR recognition or transcription leaves the device."""

    def __init__(self, weights: Path):
        # The Windows DNN importer can fail on non-ASCII absolute paths.
        net = cv2.dnn.readNetFromONNX(np.frombuffer(weights.read_bytes(), np.uint8))
        model = cv2.dnn_TextDetectionModel_DB(net)
        model.setInputSize(480, 480)
        model.setInputMean((123.675, 116.28, 103.53))
        model.setInputScale(1 / (255 * np.array([0.229, 0.224, 0.225])))
        model.setBinaryThreshold(0.25)
        model.setPolygonThreshold(0.45)
        model.setUnclipRatio(1.5)
        self.model = model

    def __call__(self, image, *, small_print=False):
        mask = np.zeros(image.shape[:2], np.uint8)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        boxes, _ = self.model.detect(bgr)
        if small_print and not len(boxes):
            self.model.setInputSize(640, 640)
            try:
                boxes, _ = self.model.detect(bgr)
            finally:
                self.model.setInputSize(480, 480)
        for box in boxes:
            cv2.fillPoly(mask, [box], 1)
        return mask.astype(np.float32)

    def oblique(self, image):
        """Recover high-confidence diagonal text before a large pigment deformation."""
        h, w = image.shape[:2]
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        mask = np.zeros((h, w), np.uint8)
        for angle in (35, -35):
            # Fit every corner into a square. A clipped stroke is easy to
            # mistake for a complete word at a different orientation.
            size = max(h, w)
            transform = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 0.75)
            transform[:, 2] += [(size - w) / 2, (size - h) / 2]
            rotated = cv2.warpAffine(bgr, transform, (size, size), borderMode=cv2.BORDER_REPLICATE)
            boxes, scores = self.model.detect(rotated)
            inverse = cv2.invertAffineTransform(transform)
            for box, score in zip(boxes, scores, strict=True):
                _, _, a, b = cv2.boundingRect(box)
                if score < 0.87 or a < max(1.8 * b, 0.085 * size) or a * b > 0.15 * h * w:
                    continue
                original = cv2.transform(np.float32(box)[None], inverse)[0]
                cv2.fillPoly(mask, [np.rint(original).astype(np.int32)], 1)
        return mask

    def overprint(self, image):
        """Look for spaced type and light outline fonts missed in a color thumbnail."""
        mask = np.zeros(image.shape[:2], np.uint8)
        # Near-white ink stays bright in all channels even over saturated paint.
        white = np.clip((image.min(2).astype(np.float32) - 163) * (255 / 64), 0, 255).astype(np.uint8)
        for size, pic in [
            (960, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)),
            (640, cv2.cvtColor(255 - white, cv2.COLOR_GRAY2BGR)),
        ]:
            self.model.setInputSize(size, size)
            try:
                boxes, confidence = self.model.detect(pic)
            finally:
                self.model.setInputSize(480, 480)
            if not len(boxes):
                continue
            for box, score in zip(boxes, confidence, strict=True):
                _, _, w, h = cv2.boundingRect(box)
                if score < 0.85 or w < 1.7 * h or w < image.shape[1] * 0.046 or w * h > 0.17 * mask.size:
                    continue
                cv2.fillPoly(mask, [box], 1)
        # Widely tracked captions may lose the first or last character.
        # Search an extra character width for actual ink, not a solid box.
        u = min(mask.shape) / 640
        pad = np.ones((2 * round(2 * u) + 1, 2 * round(20 * u) + 1), np.uint8)
        return cv2.dilate(mask, pad)


@dataclass
class Plan:
    # All spatial arrays except the 2-vector fields are H x W.
    flow: np.ndarray
    sway: np.ndarray
    axis: np.ndarray
    ripple: np.ndarray
    light: np.ndarray
    guard: np.ndarray
    cutout: np.ndarray | None
    subject: str


def refine_cutout(image, seed, prior):
    """Recover fine connected strokes if foreground and background colors separate."""
    bins = image.astype(np.int32) // 8
    code = bins[:, :, 0] * 1024 + bins[:, :, 1] * 32 + bins[:, :, 2]

    def histogram(weights):
        hist = np.bincount(code.ravel(), weights=weights.ravel(), minlength=32**3)
        hist = hist.reshape(32, 32, 32).astype(np.float32)
        for axis in range(3):
            a = np.pad(np.moveaxis(hist, axis, 0), ((1, 1), (0, 0), (0, 0)))
            hist = np.moveaxis((a[:-2] + 4 * a[1:-1] + a[2:]) / 6, 0, axis)
        return hist.ravel()

    fg, bg = histogram(seed), histogram(1 - seed)
    score = (fg / (fg + bg + 0.15))[code]
    if (score[seed > 0] > 0.6).mean() < 0.5:
        return seed
    possible = (score > 0.44) | ((seed > 0) & (score > 0.08))
    _, groups = cv2.connectedComponents(possible.astype(np.uint8))
    support = seed * (prior > 0.7 * peak(prior))
    keep = np.bincount(groups.ravel(), weights=support.ravel()) > 15
    keep[0] = False
    result = cv2.morphologyEx(keep[groups].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if (result & seed).sum() < 0.68 * seed.sum() or result.sum() > 1.5 * seed.sum():
        return seed
    return result


def isolate(image, prior, *, hair=False, wide=False):
    """Refine one localized fabric/hair proposal. Reject a catastrophic flood."""
    h, w = image.shape[:2]
    if peak(prior) <= 0 or min(h, w) < 32:
        return None
    prob = cv2.resize(prior, (w, h), interpolation=cv2.INTER_LINEAR) / peak(prior)
    seed = (prob > 0.68).astype(np.uint8)
    if not 0.008 < seed.mean() < (0.72 if wide else 0.42):
        return None
    far = cv2.distanceTransform(1 - seed, cv2.DIST_L2, 3) > 0.34 * min(h, w)
    labels = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    labels[far] = cv2.GC_BGD
    if hair or wide:
        # A garment can join a lock of hair, and a flagpole can touch the cloth.
        # Keep the graph cut near the region supported by the semantic probe.
        labels[prob < SUPPORT_FLOOR] = cv2.GC_BGD
    labels[prob > 0.58] = cv2.GC_PR_FGD
    labels[prob > 0.93] = cv2.GC_FGD
    if not np.any(labels == cv2.GC_FGD) or not np.any(labels == cv2.GC_BGD):
        return None
    cv2.setRNGSeed(712)
    cv2.grabCut(image, labels, None, None, None, 3, cv2.GC_INIT_WITH_MASK)
    fg = (labels % 2).astype(np.uint8)
    _, groups = cv2.connectedComponents(fg)
    support = np.bincount(groups.ravel(), weights=seed.ravel())
    keep = support > max(8, 0.025 * seed.sum())
    keep[0] = False
    fg = keep[groups].astype(np.uint8)
    if not 0.01 < fg.mean() < min(0.81 if wide else 0.48, 2.6 * seed.mean()):
        return None
    return fg


def make_plan(image, prediction, materials, detected_text, *, layers=True):
    """Use separate displacement, activity and material estimates, never filenames."""
    h, w = image.shape[:2]
    if prediction.ndim != 3 or len(prediction) != 9 or not np.isfinite(prediction).all():
        raise ValueError("Expected finite 9-channel motion predictions")
    if detected_text.shape != (h, w):
        raise ValueError("Mismatched text guard")
    unit = min(w, h) / 512
    size = (w, h)

    def full(field):
        return cv2.resize(field, size, interpolation=cv2.INTER_LINEAR).astype(np.float32)

    def material(key):
        return blur(full(materials[key]), 3 * unit)

    # The wide feather prevents a moving contour from tearing the edge of a letter.
    ink = detected_text.astype(np.float32)
    if "type" in materials:
        ink = np.maximum(ink, smoothstep(material("type"), 0.38, 0.62))
    guard = np.maximum(ink, blur(cv2.dilate(ink, np.ones((7, 7), np.uint8)), 5 * unit))
    free = 1 - guard
    gates = 1 / (1 + np.exp(-np.clip(prediction[4:], -30, 30)))
    flow, shake, wave, foliage, ripple = [full(blur(p, 0.65)) for p in gates]
    # Direction and magnitude are learned separately. Smooth the direction
    # before converting it to a warp to suppress patch-scale discontinuities.
    vectors = [full(blur(v, 1.1)) for v in prediction[:4]]
    direction = np.dstack(vectors[:2])
    axis = np.dstack(vectors[2:])
    axis /= np.maximum(np.linalg.norm(axis, axis=2, keepdims=True), 0.075)
    support = np.maximum.reduce((wave, 0.85 * foliage, 0.7 * shake))
    cutout, subject = None, "scene"
    if materials:
        face = smoothstep(material("face"), 0.20, 0.60)
        free *= 1 - 0.95 * face
        cloth = blur(
            materials["fabric"]
            + 0.65 * materials["flag"]
            - 0.5 * materials["apparel"]
            - 0.3 * materials["type"],
            1,
        ).clip(0, 1)
        hair = blur(materials["hair"] * (1 - materials["face"]), 0.6)
        if peak(hair) >= 0.40:
            subject = "hair"
            prior = hair
        elif peak(cloth) > 0.15 and peak(flow) < 0.55:
            subject = "fabric"
            prior = cloth
        if subject != "scene":
            confidence = full(smoothstep(prior / max(peak(prior), 0.01), SUPPORT_FLOOR, 0.90))
            support = np.maximum(support, confidence)
            if layers and ink.mean() < 0.07:
                cutout = isolate(image, prior, hair=subject == "hair")
            if cutout is not None:
                if subject == "fabric":
                    cutout = refine_cutout(image, cutout, confidence)
                    support = np.maximum(confidence, cutout * np.float32(0.78))
                else:
                    support = confidence
        water = material("water")
        # Propagate a consistent travel direction through a contiguous sky,
        # keeping people and bright highlights out of the moving layer.
        sky = material("sky")
        mean_direction = direction.mean(axis=(0, 1))
        coherence = np.linalg.norm(mean_direction) / max(0.001, np.linalg.norm(direction, axis=2).mean())
        if subject == "scene" and coherence > 0.75 and peak(flow) > 0.5:
            velocity = mean_direction / max(np.linalg.norm(mean_direction), 0.001)
            sky_support = smoothstep(sky, 0.32, 0.68) * (1 - smoothstep(water, 0.12, 0.48))
            sky_support *= 1 - smoothstep(material("figure"), 0.2, 0.6)
            hold = 0
            if sky.mean() > 0.4:
                hold = _sky_detail(image, unit)
                highlights = smoothstep(image.max(axis=2).astype(np.float32) / 255, 0.60, 0.95)
                if highlights.mean() < 0.25:
                    hold = np.maximum(hold, blur(highlights, max(2, unit * 6)))
            flow = np.maximum(flow, 0.72 * sky_support) * (1 - hold)
            direction += (0.31 * sky_support)[..., None] * velocity
        ripple = np.maximum(ripple, 0.76 * smoothstep(water, 0.22, 0.63) * (1 - flow))
        support = np.maximum(support, 0.60 * smoothstep(material("foliage"), 0.32, 0.78))
        if subject == "scene":
            # An uncertain shake on a face or torso should not outrank water or sky.
            support *= 1 - 0.72 * smoothstep(material("figure"), 0.28, 0.7)
            if water.mean() > 0.2 and peak(flow) < 0.42 and peak(ripple) > 0.4:
                subject = "water"
                # Broad, low-frequency refraction when the image is mostly
                # water. Keep the silhouette of the main figure relatively still.
                surface = blur(ripple, max(2, 17 * unit))
                ripple = np.maximum(ripple, surface + 0.25 * smoothstep(sky, 0.20, 0.48))
                ripple *= 1 - 0.65 * material("figure")
                support = np.maximum(support, 0.5 * material("apparel"))
        else:
            ripple *= 1 - confidence
            flow *= 1 - confidence
    flow = smoothstep(flow, 0.15, 0.80)
    direction *= (flow * free)[..., None]
    # Bound the length in normalized coordinates. A nearly stationary direction
    # should remain small even when an activity logit is high.
    length = np.linalg.norm(direction, axis=2, keepdims=True)
    direction /= np.maximum(length, 0.52)
    sway = smoothstep(support, 0.12, 0.87) * free * (1 - 0.85 * flow)
    ripple = smoothstep(ripple, 0.13, 0.75) * free * (1 - 0.8 * flow) * (1 - 0.85 * sway)
    strength = np.maximum.reduce((np.linalg.norm(direction, axis=2), sway, ripple))
    luma = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    light = blur(luma**2, 3 * unit) * free
    if materials:
        light *= material("light")
    if peak(strength) < 0.10:
        subject = "low-confidence"
        # This branch only varies illumination, even if a few isolated patches
        # had nonzero flow or a spurious object was proposed.
        cutout = None
        direction.fill(0)
        sway.fill(0)
        ripple.fill(0)
        value = image.max(axis=2).astype(np.float32) / 255
        low, high = np.percentile(value, [65, 98]).tolist()
        light = smoothstep(value, low, high) * free if high - low > 0.08 else np.zeros_like(free)
    return Plan(
        direction, sway.astype(np.float32), axis, ripple.astype(np.float32), light, guard, cutout, subject
    )
