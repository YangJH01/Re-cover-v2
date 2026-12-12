"""Train, cross-validate, or evaluate a single patch head on cached image features."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .head import ARCHITECTURES, MotionHead, head_loss, load_head, save_head
from .metrics import summarize, work_metrics


def split_rows(records, mode, fold=None):
    ids, groups = set(), {}
    for row in records:
        key, group, f = row["id"], row["group"], row["fold"]
        if not key.replace("-", "").replace("_", "").isalnum() or key in ids or type(f) is not int or f < -1:
            raise ValueError("Invalid validation split")
        ids.add(key)
        if not group or groups.setdefault(group, f) != f:
            raise ValueError("A group is missing or crosses splits")
    train = [r["id"] for r in records if r["fold"] >= 0 and r["fold"] != fold]
    val = [r["id"] for r in records if r["fold"] == fold]
    if mode == "test":
        return [], [r["id"] for r in records if r["fold"] == -1]
    if not train or (mode == "cv" and not val):
        raise ValueError("Empty training or validation split")
    return train, val


def check_cache(records, metadata, budget):
    """Catch a split accidentally reused with other images, creators or resolution."""
    by_id = {row["id"]: row for row in metadata}
    if not records or len(by_id) != len(metadata):
        raise ValueError("Expected non-empty splits and unique works in the cache")
    creators, images = {}, {}
    for record in records:
        item = by_id.get(record["id"])
        if item is None or item.get("patch_budget", budget) != budget:
            raise ValueError("Feature cache and training split or resolution differ")
        fold = record["fold"]
        if (
            creators.setdefault(item["group"], fold) != fold
            or images.setdefault(item["digest"], fold) != fold
        ):
            raise ValueError("Cached author or original crosses splits")


def load_example(cache, key, view, channels):
    with np.load(cache / f"{key}.{view}.npz", allow_pickle=False) as data:
        x, y = data["features"][:channels], data["target"]
    if x.ndim != 3 or len(x) != channels or y.shape != (9, *x.shape[1:]):
        raise ValueError(f"Unexpected arrays in {key}.{view}")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite features or labels")
    return x, y


def batches(bank, keys, views, device):
    # Pad once. A one-channel validity map excludes the right/bottom padding.
    data = [bank[key, view] for view in views for key in keys]
    rows = max(x.shape[1] for x, _ in data)
    cols = max(x.shape[2] for x, _ in data)
    xs = np.zeros((len(data), len(data[0][0]), rows, cols), np.float16)
    ys = np.zeros((len(data), 9, rows, cols), np.float16)
    valid = np.zeros((len(data), 1, rows, cols), np.bool_)
    for i, (x, y) in enumerate(data):
        h, w = x.shape[1:]
        xs[i, :, :h, :w] = x
        ys[i, :, :h, :w] = y
        valid[i, :, :h, :w] = True
    return tuple(torch.from_numpy(a).to(device) for a in (xs, ys, valid))


def train_head(args, bank, keys, device):
    torch.manual_seed(args.seed)
    model = MotionHead(args.architecture, args.channels, args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)
    x, y, valid = batches(bank, keys, args.views, device)
    rng = np.random.default_rng(args.seed)
    # For equal-step comparisons, sampling work indices is independent of view count.
    work = rng.integers(len(keys), size=(args.steps, args.batch))
    view = rng.integers(len(args.views), size=work.shape)
    indices = torch.as_tensor(work + len(keys) * view, device=device)
    losses = []
    for idx in indices:
        optimizer.zero_grad(set_to_none=True)
        pred = model(x[idx].float())
        loss = head_loss(
            pred,
            y[idx].float(),
            valid[idx],
            positive_weight=args.positive_weight,
            smoothness=args.smoothness,
            direction_weight=args.direction_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
    curve = torch.stack(losses).cpu().numpy()
    if not np.isfinite(curve).all():
        raise FloatingPointError("Training diverged")
    return model.eval(), [float(part.mean()) for part in np.array_split(curve, min(10, len(curve)))]


@torch.inference_mode()
def predict(model, feature, device):
    return model(torch.from_numpy(feature).to(device=device, dtype=torch.float32)[None])[0].cpu().numpy()


def run(args):
    started = time.perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    records = json.loads(args.split.read_text(encoding="utf-8"))
    folds = sorted({r["fold"] for r in records if r["fold"] >= 0}) if args.mode == "cv" else [None]
    if args.mode == "test":
        model, budget = load_head(args.checkpoint, device)
        args.channels = model.channels
        args.architecture = model.architecture
        args.width = model.width
        args.patches = budget
    metadata = json.loads((args.cache / "index.json").read_text(encoding="utf-8"))
    check_cache(records, metadata, args.patches)
    if not folds:
        raise ValueError("No development folds")
    args.dest.mkdir(parents=True, exist_ok=True)
    bank, metrics, training = {}, {}, []
    for fold in folds:
        train, validation = split_rows(records, args.mode, fold)
        if args.mode == "test" and not validation:
            raise ValueError("No test examples")
        for keys, views in ((train, args.views), (validation, ["full"])):
            for k in keys:
                for v in views:
                    if (k, v) not in bank:
                        bank[k, v] = load_example(args.cache, k, v, args.channels)
        if train:
            start = time.perf_counter()
            model, loss = train_head(args, bank, train, device)
            training.append(
                {
                    "fold": fold,
                    "train_count": len(train),
                    "validation_count": len(validation),
                    "loss": loss,
                    "train_s": time.perf_counter() - start,
                }
            )
            if args.mode == "fit":
                save_head(model, args.dest / "head.safetensors", budget=args.patches)
        for key in validation:
            x, y = bank[key, "full"]
            pred = predict(model, x, device)
            metrics[key] = work_metrics(pred, y)
            if args.save_predictions:
                np.save(args.dest / f"{key}.npy", pred, allow_pickle=False)
    summary = summarize(list(metrics.values()))
    report = {
        "settings": vars(args),
        "training": training,
        "summary": summary,
        "per_work": metrics,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": time.perf_counter() - started,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
    }
    (args.dest / "results.json").write_text(json.dumps(report, default=str, indent=2, allow_nan=False))
    print(
        args.dest.name,
        report["parameters"],
        round(report["seconds"], 2),
        {k: round(v["mean"], 4) for k, v in summary.items()},
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cv", "fit", "test"))
    parser.add_argument("cache", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="spatial")
    parser.add_argument("--channels", type=int, choices=(384, 768), default=384)
    parser.add_argument("--width", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--patches", type=int, choices=(576, 1296), default=576)
    parser.add_argument("--views", nargs="+", choices=("full", "center", "active"), default=["full"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=712)
    parser.add_argument("--positive-weight", type=float, default=3.0)
    parser.add_argument("--smoothness", type=float, default=0.0)
    parser.add_argument("--direction-weight", type=float, default=0.0)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if (args.mode == "test") != (args.checkpoint is not None):
        parser.error("Supply --checkpoint only in test mode")
    if (
        min(args.steps, args.batch, args.lr, args.positive_weight) <= 0
        or min(args.smoothness, args.direction_weight) < 0
    ):
        parser.error("Expected positive training parameters and nonnegative smoothness")
    run(args)


if __name__ == "__main__":
    main()
