"""Cache aligned frozen features and weak supervision for a private scene corpus.

index.json supplies id and group. Each id references a PNG and a companion
NPZ containing an HWC map in the same normalized coordinate system. Channels:
flow x/y, shake x/y, travelling wave, foliage sway, surface ripple.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .encoder import PatchEncoder
from .inputs import grid_size, open_rgb


def strengths(maps):
    """Keep type-specific strength separate from the signed displacement."""
    return np.dstack([np.linalg.norm(maps[..., i : i + 2], axis=-1) for i in (0, 2)] + [maps[..., 4:]]).clip(
        0, 1
    )


def area(values, grid):
    # INTER_AREA in OpenCV accepts at most four channels for arbitrary ratios.
    return np.dstack(
        [cv2.resize(values[..., i], grid, interpolation=cv2.INTER_AREA) for i in range(values.shape[-1])]
    )


def square_bounds(score, view):
    """A crop chosen with the target map must only be used in training."""
    h, w = score.shape
    side = min(h, w)
    start = abs(h - w) // 2
    if view == "active":
        axis = 0 if w >= h else 1
        sums = np.r_[0.0, score.sum(axis=axis, dtype=np.float64).cumsum()]
        coverage = sums[side:] - sums[:-side]
        best = np.flatnonzero(np.isclose(coverage, coverage.max(), rtol=1e-6))
        start = int(best[np.argmin(np.abs(best - start))])
    elif view != "center":
        raise ValueError(f"unknown crop: {view}")
    x, y = (start, 0) if w >= h else (0, start)
    return x, y, x + side, y + side


def prepare_view(image, maps, view, budget):
    if maps.ndim != 3 or not maps.size or maps.shape[2] != 7 or not np.isfinite(maps).all():
        raise ValueError("Expected a finite H x W x 7 target")
    h, w = maps.shape[:2]
    if abs((image.width / image.height) / (w / h) - 1) > 0.02:
        raise ValueError("Image and target aspect ratios differ")
    if view != "full":
        bounds = square_bounds(strengths(maps).max(axis=-1), view)
        ratio = np.array([image.width / w, image.height / h] * 2)
        image = image.crop(tuple(np.rint(np.array(bounds) * ratio).astype(int)))
        x0, y0, x1, y1 = bounds
        maps = maps[y0:y1, x0:x1].copy()
        # Displacement units are fractions of the original width and height.
        # Preserve the direction in pixel space but store opacity separately.
        mask = strengths(maps)
        maps[..., :4] *= [w / (x1 - x0), h / (y1 - y0)] * 2
    else:
        mask = strengths(maps)
    grid = grid_size(image.size, budget)
    target = np.dstack([area(maps[..., :4], grid), area(mask, grid)])
    return image, grid, target.transpose(2, 0, 1)


def prepare(corpus, dest, encoder, views, budget, intermediate=True):
    dest.mkdir(exist_ok=True, parents=True)
    rows = json.loads((corpus / "index.json").read_text(encoding="utf-8"))
    seen = set()
    for row in rows:
        key = row["id"]
        if not key or not key.replace("-", "").replace("_", "").isalnum() or key in seen:
            raise ValueError(f"Invalid or duplicate id: {key}")
        seen.add(key)
        row["patch_budget"] = budget
        image = open_rgb(corpus / f"{key}.png")
        with np.load(corpus / f"{key}.npz", allow_pickle=False) as data:
            maps = data["maps"].astype(np.float32)
        row["digest"] = hashlib.sha256(image.tobytes()).hexdigest()
        for view in views:
            crop, grid, target = prepare_view(image, maps, view, budget)
            vecs = encoder(crop, grid, intermediate=intermediate)
            np.savez(
                dest / f"{key}.{view}.npz",
                features=vecs.cpu().numpy().astype("float16"),
                target=target.astype("float16"),
            )
    (dest / "index.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument(
        "--views", nargs="+", choices=("full", "center", "active"), default=["full", "center", "active"]
    )
    parser.add_argument("--patches", type=int, choices=(576, 1296), default=576)
    parser.add_argument("--last-only", action="store_true")
    args = parser.parse_args()
    encoder = PatchEncoder(args.encoder)
    started = time.perf_counter()
    count = prepare(args.corpus, args.dest, encoder, args.views, args.patches, not args.last_only)
    print(f"{count} originals, {len(args.views)} views each, {time.perf_counter() - started:.2f}s")
    if encoder.device.type == "cuda":
        print(f"Peak allocated {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
