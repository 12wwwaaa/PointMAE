"""Checkpoint and evaluation utilities for the independent geometry baseline."""

import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
import torch
from torch.nn import functional as F


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def safe_auc(labels, scores):
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    if labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid ROC inputs")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("ROC requires both normal and anomalous examples")
    # Matches the original monotonic per-class min/max normalization, while
    # allowing constant scores to produce the mathematically defined AUC 0.5.
    lower, upper = scores.min(), scores.max()
    normalized = (scores - lower) / (upper - lower) if upper > lower else np.zeros_like(scores)
    return float(roc_auc_score(labels, normalized))


def project_scores(points, indices, token_scores, kernel=511):
    points = np.asarray(points)
    indices = np.asarray(indices).reshape(-1).astype(np.int64)
    scores = np.asarray(token_scores, dtype=np.float32).reshape(-1)
    if (len(indices) != len(scores) or not len(indices) or indices.min() < 0
            or indices.max() >= len(points) or kernel < 1 or kernel % 2 != 1):
        raise ValueError("Invalid score projection")
    nearest = NearestNeighbors(n_neighbors=1).fit(points[indices])
    neighbors = nearest.kneighbors(points, return_distance=False)
    projected = scores[neighbors].mean(axis=1)
    return F.avg_pool1d(torch.from_numpy(projected).reshape(1, 1, -1),
                        kernel, stride=1, padding=kernel // 2).reshape(-1).numpy()


def mean_metrics(rows):
    return {metric: float(np.mean([row[metric] for row in rows]))
            for metric in ("obj-AUROC", "pixel-AUROC")}


def stage_summary(per_class, groups, stage):
    result = {"stage": stage, "per_class": per_class,
              "mean": mean_metrics(list(per_class.values())), "by_task": {}}
    for task in range(stage):
        result["by_task"][str(task + 1)] = mean_metrics([per_class[name] for name in groups[task]])
    result["new"] = result["by_task"][str(stage)]
    result["old"] = mean_metrics([per_class[name] for group in groups[:stage - 1]
                                  for name in group]) if stage > 1 else None
    return result
