"""Compare object pooling rules on the four saved sequential evaluations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from geometry_cl_utils import atomic_json, digest, json_digest, safe_auc
from train_val_geometry_cl import ROOT, split_audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.run / "protocol.json").read_text())
    _, tests, groups, _ = split_audit(protocol["config"])
    for path, expected in protocol["meta_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError("Metadata changed: " + path)
    results = []
    for stage, dataset in enumerate(tests, 1):
        cache = args.run / ("eval_task_%d" % stage)
        baseline = json.loads((args.run / ("metrics_task_%d.json" % stage)).read_text())
        identity = {"protocol": json_digest(protocol), "checkpoint": digest(ROOT / baseline["checkpoint"])}
        if json.loads((cache / "manifest.json").read_text()) != identity:
            raise ValueError("Cache identity mismatch: " + str(cache))
        rows = defaultdict(list)
        for meta in dataset.metas:
            with np.load(cache / (json_digest(meta) + ".npz"), allow_pickle=False) as saved:
                scores = saved["score"].reshape(-1)
            if not np.isfinite(scores).all():
                raise ValueError("Invalid score: " + meta["filename"])
            boundary = len(scores) - max(1, (len(scores) + 99) // 100)
            rows[meta["clsname"]].append(
                (meta["label"], float(scores.max()), float(np.partition(scores, boundary)[boundary:].mean()))
            )
        classes = {}
        for name, examples in rows.items():
            labels, maximum, top = zip(*examples)
            reference = baseline["per_class"][name]
            auc = safe_auc(labels, maximum)
            if len(labels) != reference["test_clouds"] or not np.isclose(auc, reference["obj-AUROC"], atol=1e-8, rtol=0):
                raise ValueError("Baseline score mismatch: " + name)
            classes[name] = {"max": auc, "top1pct": safe_auc(labels, top)}
        by_task = [{key: float(np.mean([classes[name][key] for name in names]))
                    for key in ("max", "top1pct")} for names in groups[:stage]]
        results.append({"stage": stage, "identity": identity, "per_class": classes, "by_task": by_task,
                        "mean": {key: float(np.mean([row[key] for row in classes.values()]))
                                 for key in ("max", "top1pct")}})
        print(stage, results[-1]["mean"], flush=True)
    bwt = {key: float(np.mean([results[-1]["by_task"][i][key] - row["by_task"][i][key]
                               for i, row in enumerate(results[:-1])])) for key in ("max", "top1pct")}
    atomic_json(args.output, {"stages": results, "object_bwt": bwt, "source_sha256": digest(Path(__file__))})


if __name__ == "__main__":
    main()
