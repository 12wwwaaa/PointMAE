"""Compare label-free retrieval scores before and after the first increment."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch
from torch.nn import functional as F
import yaml

from geometry_cl_utils import atomic_json, digest, mean_metrics, safe_auc
from models.model_helper import ModelHelper
from run_geometry_task1_pilot import encode, read_sample
from train_val_geometry_cl import ROOT, setup, split_audit


TOKENS_PER_CLOUD = 2048
REFERENCE_CLOUDS = 4
TOP_FRACTION = 0.01


def unit(features):
    return F.normalize(features, dim=-1)


def centroid(features):
    return unit(unit(features).mean(dim=0))


def nearest(query, bank, k=1):
    distances, neighbors = [], []
    for chunk in query.split(256):
        values, indices = torch.cdist(chunk, bank).topk(k, largest=False, sorted=True)
        distances.append(values)
        neighbors.append(indices[:, 0])
    return torch.cat(distances), torch.cat(neighbors)


def farthest_subset(features, count):
    candidates = features.cpu().numpy()
    selected = np.empty(count, dtype=np.int64)
    nearest_squared = np.full(len(candidates), np.inf, dtype=np.float32)
    for step in range(count):
        index = int(nearest_squared.argmax())
        selected[step] = index
        delta = candidates - candidates[index]
        np.minimum(nearest_squared, np.einsum("ij,ij->i", delta, delta), out=nearest_squared)
        nearest_squared[index] = -np.inf
    return features[selected]


def raw_maps(tokens, banks, is_old):
    if "coreset" in banks:
        maps = {key: nearest(tokens, bank)[0][:, 0] for key, bank in banks.items()}
        return maps, None
    old, expanded, fixed = banks["old"], banks["expanded"], banks["fixed"]
    distance, expanded_match = nearest(tokens, expanded)
    fixed_distances, _ = nearest(tokens, fixed, k=3)
    chosen_clouds = (banks["descriptors"] @ centroid(tokens)).topk(REFERENCE_CLOUDS).indices
    routed_bank = banks["by_cloud"][chosen_clouds].flatten(0, 1)
    variants = {
        "expanded_l2": distance[:, 0],
        "fixed_l2": fixed_distances[:, 0],
        "fixed_l2_k3": fixed_distances.mean(dim=1),
        "fixed_unit_l2": nearest(unit(tokens), banks["unit"])[0][:, 0],
        "fixed_routed_l2": nearest(tokens, routed_bank)[0][:, 0],
    }
    if is_old:
        variants["old_l2"] = nearest(tokens, old)[0][:, 0]
        if (variants["expanded_l2"] > variants["old_l2"] + 1e-4).any():
            raise RuntimeError("Expanding the bank unexpectedly raised a nearest distance")
    return variants, expanded_match.ge(len(old))


def object_scores(score):
    count = max(1, int(np.ceil(len(score) * TOP_FRACTION)))
    return float(score.max()), float(np.partition(score, len(score) - count)[-count:].mean())


def evaluate_class(samples, test, backbone, banks, kernel, is_old, name):
    labels, masks, scores = [], [], {}
    selected, totals = np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64)
    for number, index in enumerate(samples, 1):
        points, mask = read_sample(test, index)
        features = encode(backbone, points)
        tokens = features["xyz_features"][0].T.contiguous().cuda()
        variants, cross_task = raw_maps(tokens, banks, is_old)
        indices = features["center_idx"].numpy().reshape(-1)
        nearest_center = NearestNeighbors(n_neighbors=1).fit(points[indices])
        projection = nearest_center.kneighbors(points, return_distance=False).reshape(-1)
        maps = torch.stack(list(variants.values())).cpu().numpy()[:, projection]
        smoothed = F.avg_pool1d(torch.from_numpy(maps[:, None]), kernel,
                               stride=1, padding=kernel // 2)[:, 0].numpy()
        for method, mapped in zip(variants, smoothed):
            scores.setdefault(method, []).append(mapped)
        if is_old and cross_task is not None:
            matches = cross_task.cpu().numpy()
            # Measure attribution at the actual sampled centers before smoothing.
            center_mask = mask[indices].astype(np.int64)
            selected += np.bincount(center_mask[matches], minlength=2)
            totals += np.bincount(center_mask, minlength=2)
        labels.append(test.metas[index]["label"])
        masks.append(mask)
        if number in (1, len(samples)) or number % 20 == 0:
            print("%s %d/%d" % (name, number, len(samples)), flush=True)
    flat_masks = np.concatenate(masks)
    metrics = {}
    for method, point_scores in scores.items():
        maximum, top_mean = zip(*(object_scores(row) for row in point_scores))
        metrics[method] = {
            "obj-AUROC": safe_auc(labels, maximum),
            "obj-top1pct-AUROC": safe_auc(labels, top_mean),
            "pixel-AUROC": safe_auc(flat_masks, np.concatenate(point_scores)),
        }
    return {"metrics": metrics, "cross_task_counts": selected.tolist(), "center_counts": totals.tolist()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--coreset", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    setup(config["seed"])
    train, test, groups, metadata_paths = split_audit(config)
    backbone = ModelHelper(config["net"]).backbone.cuda().eval()
    rng = np.random.RandomState(config["seed"])
    parts, descriptors = [], []
    for stage in train[:2]:
        for index in range(len(stage)):
            points, _ = read_sample(stage, index)
            tokens = encode(backbone, points)["xyz_features"][0].T.contiguous().cuda()
            descriptors.append(centroid(tokens))
            subset = rng.choice(len(tokens), TOKENS_PER_CLOUD, replace=False)
            parts.append(tokens[subset])
            print("Bank cloud %d" % len(parts), flush=True)
    old_clouds = len(train[0])
    tokens_old = old_clouds * TOKENS_PER_CLOUD
    quota, remainder = divmod(tokens_old, len(parts))
    if remainder or quota < 3:
        raise RuntimeError("The fixed bank requires an equal quota for each training cloud")
    expanded = torch.cat(parts)
    by_cloud = torch.stack([part[:quota] for part in parts])
    fixed = by_cloud.flatten(0, 1)
    banks = {"old": expanded[:tokens_old], "expanded": expanded, "fixed": fixed,
             "unit": unit(fixed), "by_cloud": by_cloud, "descriptors": torch.stack(descriptors)}
    if args.coreset:
        banks = {"fixed": fixed, "coreset": torch.cat([farthest_subset(part, quota) for part in parts])}
    source_paths = (Path(__file__).resolve(), ROOT / "tools/run_geometry_task1_pilot.py",
                    ROOT / "tools/geometry_cl_utils.py", ROOT / "tools/train_val_geometry_cl.py",
                    ROOT / "models/backbones/pointmae_standard.py")
    report = {"config": config, "smoke": args.smoke, "old_classes": groups[0], "new_classes": groups[1],
              "metadata_sha256": {str(path): digest(path) for path in metadata_paths[:4]},
              "source_sha256": {str(path): digest(path) for path in source_paths},
              "weights_sha256": digest(ROOT / config["net"][0]["kwargs"]["checkpoint_path"]),
              "bank_sizes": {key: len(banks[key]) for key in
                             (("fixed", "coreset") if args.coreset else ("old", "expanded", "fixed"))},
              "fixed_feature_bytes": fixed.numel() * fixed.element_size(),
              "router_descriptor_bytes": 0 if args.coreset else
              banks["descriptors"].numel() * banks["descriptors"].element_size(),
              "reference_clouds": None if args.coreset else REFERENCE_CLOUDS,
              "coreset": {"method": "farthest_first_l2", "candidates": TOKENS_PER_CLOUD,
                          "quota_per_cloud": quota, "first_index": 0} if args.coreset else None,
              "object_top_fraction": TOP_FRACTION, "per_class": {}}
    atomic_json(output / "protocol.json", report)
    for name in groups[0] + groups[1]:
        indices = [i for i, meta in enumerate(test[1].metas) if meta["clsname"] == name]
        if args.smoke:
            indices = [next(i for i in indices if test[1].metas[i]["label"] == label) for label in (0, 1)]
        result = evaluate_class(indices, test[1], backbone, banks, config["evaluation"]["smooth_kernel"],
                                name in groups[0], name)
        report["per_class"][name] = result
        atomic_json(output / "progress.json", report)
    report["groups"] = {}
    for label, names in (("old", groups[0]), ("new", groups[1]), ("all_seen", groups[0] + groups[1])):
        rows = [report["per_class"][name]["metrics"] for name in names]
        common_methods = set.intersection(*(set(row) for row in rows))
        report["groups"][label] = {
            method: {
                **mean_metrics([row[method] for row in rows]),
                "obj-top1pct-AUROC": float(np.mean([row[method]["obj-top1pct-AUROC"] for row in rows])),
            }
            for method in sorted(common_methods)
        }
    atomic_json(output / "results.json", report)
    print("RETRIEVAL AUDIT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
