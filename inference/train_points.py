"""Learn per-patch motion instructions for the optional Student point head."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .cover_motion.cinema.roles import POINTS
from .cover_motion.encoder import PatchEncoder, grid_size, open_rgb


def labeled_patches(size, points):
    """Read only labeled patches. An unlabeled pixel is not a negative."""
    if not isinstance(points, dict) or not points.keys() <= set(POINTS):
        raise ValueError(f"Expected a mapping from actions to point lists for {POINTS}")
    if any(not isinstance(coords, list) for coords in points.values()):
        raise ValueError("Expected one list per action")
    pairs = [(POINTS.index(name), p) for name, coords in points.items() for p in coords]
    if not points.get("hold") or len(pairs) == len(points["hold"]):
        raise ValueError("Annotate both motion and hold in each image")
    for _, point in pairs:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(type(value) not in (float, int) or not 0 <= value < 100 for value in point)
        ):
            raise ValueError("Expected [x, y] percentages in [0, 100)")
    classes, xy = map(np.asarray, zip(*pairs, strict=True))
    row, col = (xy[:, ::-1] * size / 100).astype(int).T
    return row, col, classes


def examples(features, points):
    row, col, classes = labeled_patches(features.shape[1:], points)
    local = features[:, row, col].T
    context = np.broadcast_to(features.mean((1, 2)), local.shape)
    return np.column_stack((local, context)), classes


def fit(x, y):
    """Multinomial regression with square-root frequency correction and an unpenalized intercept."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    classes = len(POINTS)
    counts = np.bincount(y, minlength=classes)
    if not counts.all():
        raise ValueError(
            f"Missing training classes: {[k for k, n in zip(POINTS, counts, strict=True) if not n]}"
        )
    features = np.column_stack((x, np.ones(len(y))))
    target = np.eye(classes)[y]
    weights = np.sqrt(len(y) / (classes * counts[y]))
    weights /= weights.mean()

    def objective(flat):
        matrix = flat.reshape(features.shape[1], classes)
        logits = features @ matrix
        nll = logsumexp(logits, axis=1) - (logits * target).sum(1)
        grad = features.T @ ((softmax(logits, axis=1) - target) * weights[:, None])
        grad[:-1] += matrix[:-1]
        loss = nll @ weights + 0.5 * np.sum(matrix[:-1] ** 2)
        return loss, grad.ravel()

    result = minimize(
        objective,
        np.zeros(features.shape[1] * classes),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 800, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(features.shape[1], classes).astype(np.float32)


def read_data(manifest, encoder):
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record["split"] not in ("train", "validation"):
            raise ValueError("Use a train or validation split for each whole image")
        image = open_rgb(manifest.parent / record["image"])
        key = image.size, hashlib.sha256(image.tobytes()).digest()
        if key in seen:
            raise ValueError("Repeated image in annotation file")
        seen.add(key)
        patches = encoder(image, grid_size(image.size, 1296), intermediate=True)
        # Use the same precision as the training feature store.
        x, y = examples(patches.cpu().numpy().astype(np.float16).astype(np.float32), record["points"])
        yield record["split"], x, y


def alignment(validation, weights):
    """Average the moving-versus-held ranking within each cover, with half credit for ties."""
    from scipy.special import softmax

    scores = []
    for x, y in validation:
        moving = y != POINTS.index("hold")
        prob = 1 - softmax(x @ weights[:-1] + weights[-1], axis=1)[:, POINTS.index("hold")]
        diff = prob[moving, None] - prob[None, ~moving]
        scores.append(np.mean((diff > 0) + 0.5 * (diff == 0)))
    return float(np.mean(scores))


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL with image, split and points for each cover")
    parser.add_argument("output", type=Path, help="New or existing directory without points-v1.npy")
    parser.add_argument("--encoder", type=Path, help="Local DINOv2 Small directory")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--refit", action="store_true", help="Include validation images and skip reporting")
    args = parser.parse_args()
    path = args.output / "points-v1.npy"
    if path.exists():
        parser.error(f"{path} already exists")
    torch.set_num_threads(2)
    encoder = PatchEncoder(args.encoder, args.device)
    train, validation = [], []
    for split, x, y in read_data(args.manifest, encoder):
        pool = train if split == "train" or args.refit else validation
        pool.append((x, y))
    if not train:
        parser.error("No training covers")
    x, y = (np.concatenate(column) for column in zip(*train, strict=True))
    weights = fit(x, y)
    report = {"train_images": len(train), "train_points": len(y), "validation_images": len(validation)}
    if validation:
        report["within_image_ranking"] = alignment(validation, weights)
    args.output.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, weights, allow_pickle=False)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
