"""Per-work, unweighted evaluation. Missing reference effects are not positives."""

import numpy as np

from .head import EFFECTS


def average_precision(score, positive):
    """Non-interpolated AP, grouping identical scores at the same threshold."""
    score = np.asarray(score).ravel()
    positive = np.asarray(positive, dtype=bool).ravel()
    if not positive.any():
        return None
    order = np.argsort(-score)
    ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    found = np.cumsum(positive[order])[ends]
    precision = found / (ends + 1)
    return float(precision @ np.diff(np.r_[0, found]) / found[-1])


def _norm(a):
    return np.linalg.norm(a, axis=0)


def vector_metrics(pred, target, cutoff=0.1):
    magnitude = _norm(target)
    active, static = magnitude > cutoff, magnitude < 0.02
    error = _norm(pred - target)
    length = _norm(pred)
    result = {"epe": float(error.mean()), "mse": float(np.mean((pred - target) ** 2))}
    if active.any():
        cos = (pred * target).sum(axis=0) / np.maximum(length * magnitude, 1e-8)
        result.update(
            active_epe=float(error[active].mean()),
            cosine=float(cos[active].mean()),
            reference_length=float(magnitude[active].mean()),
        )
    if static.any():
        result["static_length"] = float(length[static].mean())
    return result


def work_metrics(pred, target):
    score = 1 / (1 + np.exp(-pred[4:].clip(-30, 30)))
    labels = target[4:] > 0.1
    active = labels.any(axis=0)
    result = {"area": float(active.mean()), "ap": average_precision(score.max(0), active)}
    if not active.all() and active.any():
        result["separation"] = float(score.max(0)[active].mean() - score.max(0)[~active].mean())
    result["type_ap"] = average_precision(score, labels)
    for i, effect in enumerate(EFFECTS):
        ap = average_precision(score[i], labels[i])
        if ap is not None:
            result[effect + "_ap"] = ap
    if labels[0].any():
        result.update(vector_metrics(pred[:2], target[:2]))
    return {k: v for k, v in result.items() if v is not None}


def summarize(records):
    keys = sorted({key for r in records for key in r})
    summary = {}
    for key in keys:
        vals = [r[key] for r in records if key in r and r[key] is not None]
        if vals:
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "count": len(vals)}
    return summary
