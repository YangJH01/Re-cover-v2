"""Train the optional click recommendation and expansion weights from labeled covers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .cover_motion.animate import display_image
from .cover_motion.cinema import affinity, anchor
from .cover_motion.cinema.roles import POINTS
from .cover_motion.inputs import open_rgb
from .train_points import labeled_patches


def training_rows(manifest):
    """Use a training cover's saved maps from a point head that did not train on it."""
    seen = set()
    for line in manifest.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["split"] not in ("train", "validation"):
            raise ValueError("Expected a train or validation split per image")
        image = open_rgb(manifest.parent / row["image"])
        key = image.size, hashlib.sha256(image.tobytes()).digest()
        if key in seen:
            raise ValueError("Repeated image in annotation file")
        seen.add(key)
        if row["split"] != "train":
            continue
        yield image, manifest.parent / row["selection"], row["points"]


def read_data(manifest):
    for image, path, marks in training_rows(manifest):
        with np.load(path, allow_pickle=False) as data:
            layers = [data[f"arr_{i}"] for i in range(5)]
            text = data["text"].astype(np.float32)
        rgb = display_image(image, max(text.shape))
        if rgb.shape[:2] != text.shape or layers[0].shape[0] != len(POINTS):
            raise ValueError("Saved selection does not match the source image or point model")
        yield rgb, layers, text, marks


def example(rgb, layers, text, points):
    """Generate one categorical density per action, plus pairs of distinct labeled cells."""
    scores = layers[0]
    h, w = scores.shape[1:]
    y, x, label = labeled_patches((h, w), points)
    patch = y * w + x
    hold = POINTS.index("hold")
    visual = anchor.appearance(rgb, (h, w))
    anchors = []
    for kind in points:
        if kind == "hold" or not points[kind]:
            continue
        ids = patch[label == POINTS.index(kind)]
        target = np.zeros(h * w, np.float32)
        np.add.at(target, ids, 1 / len(ids))
        design = anchor.features(scores, text, kind, visual)
        anchors.append((design, target))

    queries, others = [], []
    for i, (tag, pos) in enumerate(zip(label, patch, strict=True)):
        valid = patch != pos
        if tag == hold or not (valid & (label == tag)).any() or not (valid & (label == hold)).any():
            continue
        selected = np.flatnonzero(valid)
        queries.extend([i] * len(selected))
        others.extend(selected)
    if not queries:
        return anchors, None
    banks = [affinity.channels(v) for v in layers]
    features = affinity.features(
        banks, patch[queries], patch[others], label[queries], (h, w)
    )
    return anchors, (features, (label[queries] == label[others]).astype(int))


def fit_anchor(rows):
    x, y = (np.concatenate(v) for v in zip(*rows, strict=True))
    sizes = [len(t) for _, t in rows]
    indices = np.cumsum([0, *sizes[:-1]])
    group = np.repeat(np.arange(len(rows)), sizes)
    scale = np.maximum(x.std(0), 0.025)
    x = np.ascontiguousarray(x / scale, dtype=np.float64)

    def loss(w):
        # One spatial softmax per action per cover. Sizes may differ between images.
        logits = x @ w
        peak = np.maximum.reduceat(logits, indices)
        exp = np.exp(logits - peak[group])
        total = np.add.reduceat(exp, indices)
        nll = (peak + np.log(total)).sum() - y @ logits
        grad = x.T @ (exp / total[group] - y) + 5 * w
        return nll + 2.5 * (w @ w), grad

    result = minimize(
        loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
        options={"maxiter": 400, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return np.float32(result.x / scale)


def fit_affinity(rows):
    if not rows:
        raise ValueError("Mark at least two distinct patches with the same motion and one held patch")
    x, y = (np.concatenate(v) for v in zip(*rows, strict=True))
    avg = x.mean(0)
    std = x.std(0).clip(0.02)
    data = np.column_stack(((x - avg) / std, np.ones(len(x))))
    # Each training cover starts with equal weight, then balance positive and negative pairs.
    weights = np.concatenate([np.full(len(t), 1 / len(t)) for _, t in rows])
    weights *= len(weights) / weights.sum()
    fraction = (y @ weights) / weights.sum()
    weights *= 0.5 / np.where(y == 1, fraction, 1 - fraction)

    def loss(beta):
        logits = data @ beta
        nll = weights @ (np.logaddexp(0, logits) - logits * y)
        grad = data.T @ (weights * (expit(logits) - y))
        grad[:-1] += beta[:-1]
        return nll + 0.5 * np.sum(beta[:-1] ** 2), grad

    result = minimize(
        loss, np.zeros(data.shape[1]), method="L-BFGS-B", jac=True,
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(result.message)
    v = result.x[:-1] / std
    return np.float32(np.append(v, result.x[-1] - avg @ v))


def train(records, output):
    names = [affinity.FILE, anchor.FILE]
    for name in names:
        if (output / name).exists():
            raise FileExistsError(output / name)
    pairs, anchors = [], []
    count = 0
    for record in records:
        clicks, matched = example(*record)
        anchors.extend(clicks)
        if matched is not None:
            pairs.append(matched)
        count += 1
    models = fit_affinity(pairs), fit_anchor(anchors)
    output.mkdir(parents=True, exist_ok=True)
    for name, weights in zip(names, models, strict=True):
        with (output / name).open("xb") as f:
            np.save(f, weights, allow_pickle=False)
    return dict(images=count, actions=len(anchors), pairs=sum(len(y) for _, y in pairs))


def refit_proposal(x, y):
    """Fit independent logits for eight actions and one shared deformation score."""
    # Balance local and global feature groups before applying L2.
    scales = np.concatenate([
        np.full(group.shape[1], np.linalg.norm(group - group.mean(0)) / len(group) ** 0.5)
        for group in (x[:, :16], x[:, 16:])
    ])
    if not np.isfinite(scales).all() or scales.min() < 1e-8:
        raise ValueError("Expected varied local and scene predictions")
    x = x / scales
    mean = x.mean(0)
    scale = np.sqrt(np.mean(((x - mean) ** 2).sum(1)))
    design = np.column_stack(((x - mean) / scale, np.ones(len(x))))

    def objective(flat):
        matrix = flat.reshape(design.shape[1], y.shape[1])
        logits = design @ matrix
        loss = (np.logaddexp(0, logits) - logits * y).sum() + 0.5 * (matrix[:-1] ** 2).sum()
        grad = design.T @ (expit(logits) - y)
        grad[:-1] += matrix[:-1]
        return loss, grad.ravel()

    result = minimize(
        objective, np.zeros(design.shape[1] * y.shape[1]), method="L-BFGS-B", jac=True,
        options={"maxiter": 600, "ftol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(result.message)
    matrix = result.x.reshape(design.shape[1], y.shape[1])
    weights = matrix[:-1] / scale
    return np.float32(np.vstack((weights / scales[:, None], matrix[-1] - mean @ weights)))


def train_proposal(manifest, output):
    from .cover_motion.cinema.advisor import FILE, summary
    from .cover_motion.inputs import CONCEPTS

    x, y = [], []
    for _, path, marks in training_rows(manifest):
        with np.load(path, allow_pickle=False) as data:
            points = data["arr_0"]
            concepts = data["concepts"]
        if points.shape[0] != len(POINTS) or concepts.shape != (len(CONCEPTS),):
            raise ValueError("Expected matching patch and scene scores")
        labeled_patches(points.shape[1:], marks)
        x.append(summary(points, concepts))
        actions = [bool(marks.get(name)) for name in POINTS[:-1]]
        target = (int(any(actions[:5])) + int(not any(actions[5:]))) / 2
        y.append([*actions, target])
    if not x:
        raise ValueError("No training covers")
    weights = refit_proposal(np.asarray(x, np.float64), np.asarray(y, np.float64))
    output.mkdir(parents=True, exist_ok=True)
    with (output / FILE).open("xb") as f:
        np.save(f, weights, allow_pickle=False)
    return {"images": len(y), "actions": len(POINTS) - 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Point annotation JSONL with an added selection path")
    parser.add_argument("output", type=Path, help="Directory without existing selector weights")
    parser.add_argument("--proposal", action="store_true", help="Fit automatic proposals from the same file format")
    args = parser.parse_args()
    if args.proposal:
        report = train_proposal(args.manifest, args.output)
    else:
        report = train(read_data(args.manifest), args.output)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
