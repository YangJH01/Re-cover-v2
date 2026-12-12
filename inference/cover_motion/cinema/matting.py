"""Estimate only the occluded strip revealed when a layer moves."""

import hashlib

import cv2
import numpy as np

from ..planner import blur
from ..studio.core import kernel, patch, restore_border, smooth

# Only this specific Big-LaMa TorchScript artifact is accepted.
LAMA_SHA = "7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c"


class Inpaint:
    """Optional local inpainting. The default path only uses the source neighbourhood."""

    def __init__(self, path=None, device="cpu"):
        self.device = device
        self.model = None
        self.path = path

    def __call__(self, source, mask, margin):
        if self.path is None:
            return restore_border(source, mask, margin)
        import torch

        if self.model is None:
            with self.path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != LAMA_SHA:
                    raise ValueError("Unexpected Big-LaMa checkpoint")
                f.seek(0)
                self.model = torch.jit.load(f, map_location=self.device).eval()
        h, w = mask.shape
        scale = min(1, 640 / max(h, w))
        grid = tuple(max(8, round(v * scale / 8) * 8) for v in [w, h])
        hole = cv2.dilate(mask, kernel(margin))
        rgb = cv2.resize(source, grid, interpolation=cv2.INTER_AREA)
        small = cv2.resize(hole, grid, interpolation=cv2.INTER_NEAREST_EXACT)
        with torch.inference_mode():
            pixels = (
                torch.from_numpy(rgb.transpose(2, 0, 1).copy()[None]).to(self.device, dtype=torch.float32)
                / 255.0
            )
            hidden = torch.from_numpy(small[None, None]).to(self.device, dtype=torch.float32)
            result = self.model(pixels, hidden)[0].cpu().numpy().transpose(1, 2, 0)
        paint = patch((w, h), result) * 255
        plate = source.astype(np.float32)
        plate[hole > 0] = paint[hole > 0]
        return plate


def matte(image, mask, inpaint):
    """Recover subpixel colors near the contour and keep the zero pose exact."""
    h, w = mask.shape
    u = min(h, w) / 640.0
    mask = np.asarray(mask > 0, np.uint8)
    if not mask.any() or mask.all():
        raise ValueError("A layer needs a visible silhouette and surrounding pixels")
    # A smooth field needs no invented texture.
    r = max(4, round(6.4 * u))
    border = (cv2.dilate(mask, kernel(2 * r)) - cv2.dilate(mask, kernel(r))) > 0
    neutral = False
    if border.any():
        tone = np.median(image[border], axis=0).astype(np.float32)
        neutral = np.percentile(abs(image[border] - tone), 88) < 11
    if neutral:
        plate = np.broadcast_to(tone, image.shape).copy()
        # Reconnect pencil-width features just outside the semantic mask.
        frontier = cv2.dilate(mask, kernel(max(4, round(14 * u))))
        ink = ((np.max(abs(image - tone), 2) > 24) & (frontier > 0)).astype(np.uint8)
        count, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
        contact = np.bincount(ids[mask > 0], minlength=count)
        attached = contact > np.maximum(2, 0.04 * stats[:, 4])
        attached[0] = False
        mask = np.maximum(mask, attached[ids].astype(np.uint8))
    else:
        plate = inpaint(image, mask, r)
    # Alpha estimated by projecting the original pixel onto the line from the
    # restored plate to the closest opaque material in RGB space.
    core = cv2.erode(mask, kernel(max(1, 1.1 * u)))
    if not core.any():
        core = mask
    width = max(2, round(3.7 * u))
    expanded = cv2.dilate(mask, kernel(width))
    distance, indices = cv2.distanceTransformWithLabels(
        1 - core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    band = (core == 0) & (expanded > 0)
    observed = image[band].astype(np.float32)
    ground = plate[band]
    pigment = image[core > 0][indices[band] - 1].astype(np.float32)
    axis = pigment - ground
    delta = observed - ground
    mag = np.sum(axis * axis, axis=1)
    frac = (np.sum(delta * axis, axis=1) / np.maximum(1, mag)).clip(0, 1)
    err = np.sum((delta - frac[:, None] * axis) ** 2, 1)
    confidence = (1 - smooth(err / (mag + 100), 0.015, 0.29)) * smooth(mag, 180, 1800)
    base = blur(mask.astype(np.float32), max(0.6, 0.66 * u))[band]
    a = base + confidence * (frac - base)
    a = np.maximum(a, mask[band] * 0.26)
    a *= 1 - smooth(distance[band], width + 1, width + 2.25)
    alpha = core.astype(np.float32)
    alpha[band] = smooth(a, 0.04, 0.94)
    # Leave uncorrelated texture on the plate rather than dragging a dark rim.
    image32 = image.astype(np.float32)
    blend = smooth(alpha, 0.045, 0.40)
    proximity = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    reach = 1 - smooth(proximity, 1.0 * u, 3.1 * u)
    residual = abs(image32 - plate).max(2)
    if neutral:
        reach = np.maximum(reach, smooth(residual, 5, 23))
    blend = np.maximum(blend, reach * smooth(residual, 8, 35))
    blend[expanded == 0] = 0
    plate = image32 + blend[..., None] * (plate - image32)
    # The smallest opacity that keeps every foreground channel in gamut.
    delta = image32[band] - plate[band]
    floor = np.maximum(delta / np.maximum(255 - plate[band], 1), -delta / np.maximum(plate[band], 1)).max(1)
    alpha[band] = np.maximum(alpha[band], floor.clip(0, 1))
    premult = image32 - plate * (1 - alpha[..., None])
    return plate, np.dstack((premult, alpha))


def narrow_part(rgb, mask):
    """Trace paired edges of a hanging strand when a box also catches a support."""
    x, y, w, h = cv2.boundingRect(mask)
    if h < 2.35 * w or min(h, w) < 10 or mask.mean() > 0.13:
        return mask
    height = 200
    width = round(w * height / h)
    if width < 10:
        return mask
    pad = 6
    left = max(0, x - round(pad * h / height))
    right = min(mask.shape[1], x + w + round(pad * h / height))
    width = round((right - left) * height / h)
    area = np.s_[y : y + h, left:right]
    src = cv2.resize(rgb[area], (width, height), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32)
    prior = cv2.resize(mask[area], (width, height), interpolation=cv2.INTER_NEAREST)
    value = blur(gray, 1.15)
    edge = cv2.Sobel(value, cv2.CV_32F, 1, 0) * 0.25
    radius = np.arange(2, min(20, max(6, width // 3)))[:, None]
    x0 = np.arange(width)
    lo = np.clip(x0 - radius, 1, width - 1)
    hi = np.clip(x0 + radius, 0, width - 2)

    def boundary(e):
        return np.sign(e) * np.minimum(abs(e) / 37.0, 1.0)

    dl = boundary(edge[:, lo])
    dr = boundary(edge[:, hi])
    pivot = value[:, None, :]
    dl += 0.8 * boundary(pivot - value[:, np.maximum(0, lo - 3)])
    dr += 0.8 * boundary(value[:, np.minimum(width - 1, hi + 3)] - pivot)
    sym = np.maximum(np.minimum(dl, -dr), np.minimum(-dl, dr))
    score = 0.64 * sym + 0.19 * (abs(dl) + abs(dr)) - 0.016 * radius[None] - 0.018 * np.abs(x0 - 0.5 * width)
    score -= 1.4 * (1 - prior[:, None, :])
    score -= 2.1 * ((x0 - radius < 1) | (x0 + radius >= width - 1))
    # One dynamic program jointly tracks center and radius through low contrast rows.
    cost = score[0]
    trail = []
    offsets = [(q, p) for q in (0, -1, 1) for p in (0, -1, 1)]
    for row in score[1:]:
        a = cv2.copyMakeBorder(cost, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=-1e6)
        state = np.stack(
            [
                a[1 + q : 1 + q + len(radius), 1 + p : 1 + p + width] - 0.28 * abs(q) - 0.14 * abs(p)
                for q, p in offsets
            ]
        )
        trail.append(np.argmax(state, axis=0))
        cost = row + np.max(state, axis=0)
    j, i = np.unravel_index(cost.argmax(), cost.shape)
    centers = []
    radii = []
    for row in range(height - 1, -1, -1):
        centers.append(i)
        radii.append(int(radius[j, 0]))
        if row:
            q, p = offsets[trail[row - 1][j, i]]
            j += q
            i += p
    centers = np.array(centers[::-1])
    radii = np.array(radii[::-1])
    if (sym[np.arange(height), radii - 2, centers] > 0.18).mean() < 0.47:
        return mask
    support = np.abs(x0 - centers[:, None]) <= radii[:, None] + 0.5
    refined = np.zeros_like(mask)
    refined[area] = cv2.resize(support.astype(np.uint8), (right - left, h), interpolation=cv2.INTER_NEAREST)
    refined &= cv2.dilate(mask, kernel(1))
    return refined if 0.11 < refined.sum() / mask.sum() < 0.84 else mask
