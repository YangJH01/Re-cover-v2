"""Small optional material probe, distilled from private patch targets."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .encoder import REVISION
from .metrics import average_precision

MATERIALS = (
    "fabric",
    "hair",
    "sky",
    "water",
    "fire",
    "foliage",
    "face",
    "type",
    "figure",
    "light",
    "flag",
    "apparel",
    "falls",
)


class MaterialHead(nn.Module):
    """One visible-surface score per patch and concept. Inputs are L2 normalized."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(384, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, len(MATERIALS))
        )

    def forward(self, patches):
        return self.net(patches * math.sqrt(384))

    @torch.inference_mode()
    def maps(self, features):
        logits = self(features[:384].permute(1, 2, 0))
        return dict(zip(MATERIALS, logits.sigmoid().permute(2, 0, 1).cpu().numpy()))


def load_material(path, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("encoder_revision") != REVISION or meta.get("materials") != ",".join(MATERIALS):
            raise ValueError("Expected matching material classes and encoder")
        probe = MaterialHead()
        probe.load_state_dict({k: f.get_tensor(k) for k in f.offset_keys()})
    return probe.eval().to(device)


def is_validation(group):
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % 5 == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=712)
    parser.add_argument(
        "--omit-training-source",
        action="append",
        default=[],
        help="Exclude a source only in training, keeping the validation groups fixed",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--all", action="store_true", help="refit after evaluating the teacher agreement")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    rows = json.loads((args.cache / "index.json").read_text(encoding="utf8"))
    if args.omit_training_source:
        rows = [
            r
            for r in rows
            if r.get("source") not in args.omit_training_source
            or (not args.all and is_validation(r["group"]))
        ]
    if not rows:
        raise ValueError("No material samples")
    order = json.loads((args.cache / "queries.json").read_text(encoding="utf8"))
    if tuple(order) != MATERIALS:
        raise ValueError("Unexpected material channel order")
    features, scores, validation = [], [], []
    for row in rows:
        key = row["id"]
        if not key.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid sample id")
        with np.load(args.cache / f"{key}.npz", allow_pickle=False) as data:
            x = data["features"][:384].reshape(384, -1).T
            y = data["target"].reshape(len(MATERIALS), -1).T
        if x.shape[0] != y.shape[0] or not np.isfinite(x).all() or not np.all((y >= 0) & (y <= 1)):
            raise ValueError("Invalid material training pair")
        features.append(x)
        scores.append(y)
        validation.append(not args.all and is_validation(row["group"]))

    held = np.repeat(validation, [len(x) for x in features])
    if held.all() or (not held.any() and not args.all):
        raise ValueError("Insufficient independent source groups")
    x = torch.from_numpy(np.concatenate(features)).to(args.device)
    y = torch.from_numpy(np.concatenate(scores)).to(args.device)
    train = torch.from_numpy(np.flatnonzero(~held)).to(args.device)
    model = MaterialHead().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.0001)
    start_train = time.perf_counter()
    for _ in range(args.steps):
        batch = train[torch.randint(len(train), (2048,), device=args.device)]
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x[batch].float()), y[batch].float())
        loss.backward()
        optimizer.step()
        schedule.step()
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Training diverged")
    elapsed = time.perf_counter() - start_train
    model.eval()
    result = {
        "seed": args.seed,
        "omit_training_source": args.omit_training_source,
        "steps": args.steps,
        "training_works": len(rows) - sum(validation),
        "validation_works": sum(validation),
        "train_s": elapsed,
        "patches": len(train),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    if held.any():
        with torch.inference_mode():
            actual = model(x[held].float()).sigmoid().cpu().numpy()
            expected = y[held].float().cpu().numpy()
        result["mae"] = float(np.abs(actual - expected).mean())
        result["teacher_agreement_ap"] = {
            k: average_precision(actual[:, i], expected[:, i] > 0.5) for i, k in enumerate(MATERIALS)
        }
    args.dest.mkdir(exist_ok=True, parents=True)
    save_file(
        model.state_dict(),
        str(args.dest / "material.safetensors"),
        metadata={"materials": ",".join(MATERIALS), "encoder_revision": REVISION},
    )
    result["elapsed_s"] = time.perf_counter() - started
    result["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20 if x.is_cuda else None
    (args.dest / "results.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
