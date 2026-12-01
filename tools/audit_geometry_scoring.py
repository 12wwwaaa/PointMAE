"""Paired Task 1 score audit using a fixed trained model and its saved scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
import yaml

from geometry_cl_utils import atomic_json, digest, json_digest, mean_metrics, project_scores, safe_auc
from models.model_helper import ModelHelper
from train_val_geometry_cl import ROOT, setup, split_audit


def pool(scores, kernel):
    return F.avg_pool1d(torch.from_numpy(scores).reshape(1, 1, -1), kernel,
                        padding=kernel // 2, stride=1).reshape(-1).numpy()


def spatial_pool(points, scores, neighbors):
    tree = cKDTree(points)
    result = np.empty_like(scores)
    for start in range(0, len(points), 16384):
        end = min(start + 16384, len(points))
        _, indices = tree.query(points[start:end], k=min(neighbors, len(points)))
        result[start:end] = scores[indices].mean(axis=1)
    return result


def evaluate(rows):
    return {
        "obj-AUROC": safe_auc([row[0] for row in rows], [row[2].max() for row in rows]),
        "pixel-AUROC": safe_auc(np.concatenate([row[1] for row in rows]),
                                np.concatenate([row[2] for row in rows])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spatial-neighbors", type=int, choices=(16,))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    run_dir = ROOT / config["output_dir"]
    protocol = json.loads((run_dir / "protocol.json").read_text())
    if config != protocol["config"] or torch.__version__ != protocol["torch"]:
        raise ValueError("Configuration or PyTorch version differs from the reference")
    for path, expected in {**protocol["source_sha256"], **protocol["meta_sha256"],
                           config["net"][0]["kwargs"]["checkpoint_path"]: protocol["checkpoint_sha256"]}.items():
        if digest(ROOT / path) != expected:
            raise ValueError("Reference input changed: " + path)
    baseline = run_dir / "eval_task_1"
    weights = run_dir / "task_1_last.pth.tar"
    identity = {"protocol": json_digest(protocol), "checkpoint": digest(weights)}
    if json.loads((baseline / "manifest.json").read_text()) != identity:
        raise ValueError("Saved scores and checkpoint do not match")
    setup(config["seed"])
    checkpoint = torch.load(weights, map_location="cpu")
    if checkpoint["protocol_id"] != identity["protocol"]:
        raise ValueError("Checkpoint protocol differs from the reference")
    model = ModelHelper(config["net"]).cuda().eval()
    model.reconstruction.load_state_dict(checkpoint["reconstruction"], strict=True)
    _, test_sets, groups, _ = split_audit(config)
    dataset = test_sets[0]
    kernel = config["evaluation"]["smooth_kernel"]
    source_root = Path(dataset.data_path.replace("real3D_down", "Real3D-AD-PCD"))
    report = {"protocol": identity, "clouds": 0, "max_abs_reproduction_error": 0.0,
              "scope": "Exploratory comparison on the previously evaluated Task 1 test set",
              "kernel": kernel, "spatial_neighbors": args.spatial_neighbors, "per_class": {}}
    rng = np.random.RandomState(42)
    for name in groups[0]:
        saved_rows, reference_rows, raw_rows, spatial_rows = [], [], [], []
        order_dependence = None
        for index, meta in enumerate(dataset.metas):
            if meta["clsname"] != name:
                continue
            sources = [source_root / meta[key] for key in ("filename", "maskname") if meta.get(key)]
            fingerprint = json_digest([{"path": str(path), "size": path.stat().st_size,
                                        "mtime_ns": path.stat().st_mtime_ns} for path in sources])
            with np.load(baseline / (json_digest(meta) + ".npz"), allow_pickle=False) as cached:
                if str(cached["fingerprint"]) != fingerprint:
                    raise ValueError("Test input changed: " + meta["filename"])
                saved, mask = cached["score"], cached["mask"]
            sample = dataset[index]
            np.testing.assert_array_equal(mask, np.asarray(sample["mask"]).reshape(-1) > 0)
            with torch.no_grad():
                output = model({"pointcloud": sample["pointcloud"].float().unsqueeze(0).cuda()})
            points = sample["pointcloud"].numpy()
            raw = project_scores(points, output["center_idx"].cpu().numpy(),
                                 output["pred"].cpu().numpy(), kernel=1)
            reference = pool(raw, kernel)
            error = float(np.max(np.abs(saved - reference)))
            report["max_abs_reproduction_error"] = max(report["max_abs_reproduction_error"], error)
            np.testing.assert_allclose(reference, saved, rtol=2e-4, atol=1e-4)
            if order_dependence is None and meta["label"] == 1:
                permutation = rng.permutation(len(raw))
                permuted = pool(raw[permutation], kernel)
                restored = np.empty_like(permuted)
                restored[permutation] = permuted
                order_dependence = {
                    "filename": meta["filename"],
                    "point_score_pearson_r": float(np.corrcoef(reference, restored)[0, 1]),
                    "original_max": float(reference.max()), "permuted_max": float(restored.max()),
                }
            saved_rows.append((meta["label"], mask, saved))
            reference_rows.append((meta["label"], mask, reference))
            raw_rows.append((meta["label"], mask, raw))
            if args.spatial_neighbors:
                spatial_rows.append((meta["label"], mask, spatial_pool(points, raw, args.spatial_neighbors)))
            report["clouds"] += 1
            if report["clouds"] % 20 == 0:
                print("Audited %d/%d clouds" % (report["clouds"], len(dataset)), flush=True)
        class_result = {"cached": evaluate(saved_rows), "reference": evaluate(reference_rows),
                        "no_pool": evaluate(raw_rows), "order_probe": order_dependence}
        if args.spatial_neighbors:
            class_result["spatial"] = evaluate(spatial_rows)
        report["per_class"][name] = class_result
        print(name, json.dumps(class_result), flush=True)
    variants = ("cached", "reference", "no_pool")
    if args.spatial_neighbors:
        variants += ("spatial",)
    report["mean"] = {variant: mean_metrics([row[variant] for row in report["per_class"].values()])
                      for variant in variants}
    report["no_pool_delta_pp"] = {metric: 100 * (report["mean"]["no_pool"][metric]
                                                  - report["mean"]["reference"][metric])
                                   for metric in report["mean"]["reference"]}
    if args.spatial_neighbors:
        report["spatial_delta_pp"] = {metric: 100 * (report["mean"]["spatial"][metric]
                                                       - report["mean"]["reference"][metric])
                                      for metric in report["mean"]["reference"]}
    if report["clouds"] != len(dataset):
        raise ValueError("Incomplete audit")
    atomic_json(args.output, report)
    print(json.dumps(report["mean"]), flush=True)


if __name__ == "__main__":
    main()
