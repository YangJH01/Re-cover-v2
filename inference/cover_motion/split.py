"""Split by transitive groups of authors, exact duplicates and similar works."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def split_groups(rows, embeddings, *, seed, development, folds=5, test_fraction=0.2):
    if len(rows) != len(embeddings) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("One embedding per unique work is required")
    if not 0 <= test_fraction < 1 or folds < 2:
        raise ValueError("Invalid holdout or folds")
    vectors = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
    similarity = vectors @ vectors.T
    groups = [str(row["group"]) for row in rows]
    if any(not g or g == "None" for g in groups):
        raise ValueError("Missing creator group")
    for i, a in enumerate(rows):
        for j in range(i):
            b = rows[j]
            if groups[i] == groups[j]:
                continue
            same_art = a["digest"] == b["digest"]
            if a.get("phash") and b.get("phash"):
                same_art |= (int(a["phash"], 16) ^ int(b["phash"], 16)).bit_count() <= 8
            if same_art or similarity[i, j] >= 0.84:
                old, new = sorted((groups[i], groups[j]), reverse=True)
                groups = [new if k == old else k for k in groups]

    fixed = {k for k, row in zip(groups, rows) if row["id"] in development}
    counts = Counter(groups)

    def key(g):
        return hashlib.sha256(f"{seed}:{g}".encode()).hexdigest()

    candidates = sorted(set(groups) - fixed, key=key)
    n_test = round(test_fraction * len(counts))
    if n_test > len(candidates) or len(counts) - n_test < folds:
        raise ValueError("Not enough independent groups for this split")
    holdout = set(candidates[:n_test])
    assignment = {k: -1 for k in holdout}
    sizes = [0] * folds
    for g in sorted(set(groups) - holdout, key=lambda k: (-counts[k], key(k))):
        f = sizes.index(min(sizes))
        assignment[g] = f
        sizes[f] += counts[g]
    return [{"id": row["id"], "group": g, "fold": assignment[g]} for row, g in zip(rows, groups)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--development", nargs="*", default=[])
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=712)
    args = parser.parse_args()
    rows = json.loads((args.cache / "index.json").read_text(encoding="utf8"))
    rows = [r for r in rows if r["id"] not in args.exclude]

    def signature(r):
        with np.load(args.cache / (r["id"] + ".full.npz"), allow_pickle=False) as data:
            return data["features"][:384].astype("float32").mean((1, 2))

    records = split_groups(
        rows, np.stack([signature(r) for r in rows]), seed=args.seed, development=args.development
    )
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Number of works per fold (-1 is held out):", Counter(r["fold"] for r in records))
    print("Independent groups:", len({r["group"] for r in records}))


if __name__ == "__main__":
    main()
