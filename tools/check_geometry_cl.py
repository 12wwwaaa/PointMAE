"""Preflight exact epoch recovery and evaluation projection for the real run."""

import argparse
import copy
import fcntl
import json
import logging
import os
from pathlib import Path
import tempfile

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F
import yaml

from geometry_cl_utils import atomic_json, capture_rng, project_scores, safe_auc, stage_summary
from train_val_geometry_cl import ROOT, TrainingRun


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left.cpu(), right.cpu())
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            assert_nested_equal(first, second)
    else:
        assert left == right


def check_evaluation():
    # Nearest center scores [1,1,4,4,4], followed by the same zero-padded pool
    # used in the original evaluator. No test examples are used here.
    points = np.array([[0., 0, 0], [0.1, 0, 0], [0.9, 0, 0], [1., 0, 0], [1.1, 0, 0]])
    actual = project_scores(points, [0, 3], [1., 4.], kernel=3)
    expected = F.avg_pool1d(torch.tensor([[[1., 1., 4., 4., 4.]]]),
                            3, padding=1, stride=1).numpy().reshape(-1)
    np.testing.assert_array_equal(actual, expected)
    assert safe_auc([0, 0, 1, 1], [0., 1., 2., 3.]) == 1.0
    assert safe_auc([0, 0, 1, 1], [3., 2., 1., 0.]) == 0.0
    assert safe_auc([0, 1], [1., 1.]) == 0.5
    rng = np.random.RandomState(42)
    labels = rng.randint(0, 2, 100)
    scores = rng.randn(100)
    assert safe_auc(labels, scores) == roc_auc_score(labels, (scores - scores.min()) / (scores.max() - scores.min()))
    rows = {"old": {"obj-AUROC": 0.8, "pixel-AUROC": 0.7},
            "new": {"obj-AUROC": 0.6, "pixel-AUROC": 0.5}}
    summary = stage_summary(rows, [["old"], ["new"]], 2)
    assert summary["mean"]["obj-AUROC"] == 0.7
    assert summary["by_task"]["1"]["obj-AUROC"] == 0.8
    assert summary["new"]["obj-AUROC"] == 0.6
    return {"projection_matches_reference": True, "auc_direction_and_constant_scores_checked": True,
            "auc_matches_original_normalization": True, "stage_task_matrix_checked": True}


def check_cumulative_evaluator():
    class FixtureDataset:
        def __init__(self, root, classes):
            self.data_path = str(root)
            self.metas = []
            for name in classes:
                for label in (0, 1):
                    filename = "%s_%d.pcd" % (name, label)
                    (root / filename).write_bytes(b"fixture")
                    self.metas.append({"filename": filename, "clsname": name, "label": label})

        def __getitem__(self, index):
            label = self.metas[index]["label"]
            points = torch.zeros(13, 3, dtype=torch.float64)
            points[:, 0] = torch.arange(13) / 10 + label * 10
            return {"pointcloud": points, "mask": np.full(13, label)}

    class FixtureModel(torch.nn.Module):
        forbid_forward = False

        def forward(self, inputs):
            if self.forbid_forward:
                raise AssertionError("Resumed evaluator failed to reuse completed samples")
            points = inputs["pointcloud"]
            return {"pred": (points[:, :1, :1] + 1).expand(-1, 1, 2),
                    "center_idx": torch.tensor([[0, 12]], device=points.device)}

    with tempfile.TemporaryDirectory(prefix="geometry_eval_preflight_") as directory:
        root = Path(directory)
        run = TrainingRun.__new__(TrainingRun)
        run.output = root / "run"
        run.output.mkdir()
        run.model = FixtureModel()
        run.groups = [["old"], ["new"]]
        run.test_sets = [FixtureDataset(root, ["old"]), FixtureDataset(root, ["old", "new"])]
        run.config = {"evaluation": {"smooth_kernel": 3}}
        run.progress = {"epoch": 500, "global_step": 6000}
        run.protocol_id = "synthetic-evaluator-fixture"
        run.log = logging.getLogger("geometry_fixture")
        for stage in (1, 2):
            torch.save({"fixture_stage": stage}, run.output / ("task_%d_last.pth.tar" % stage))
        # evaluate() reports paths relative to the real repository.
        import train_val_geometry_cl as driver
        original_root = driver.ROOT
        driver.ROOT = root
        try:
            first = run.evaluate(0)
            run.model.forbid_forward = True
            repeated = run.evaluate(0)
            assert first == repeated
            run.model.forbid_forward = False
            second = run.evaluate(1)
            assert first["mean"] == {"obj-AUROC": 1.0, "pixel-AUROC": 1.0}
            assert second["old"] == second["new"] == first["mean"]
            assert set(second["by_task"]) == {"1", "2"}
            run.history = [first, second]
            run.write_summary()
            assert len((run.output / "stage_summary.csv").read_text().splitlines()) == 6
        finally:
            driver.ROOT = original_root
    return {"actual_evaluator_two_stages": True, "evaluation_cache_resume_without_forward": True,
            "old_new_metrics_and_csv_checked": True, "real_test_examples_used": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    output = ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "training.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "latest.pth.tar").exists():
            raise RuntimeError("Preflight must precede the formal run")
        report = {"evaluation": check_evaluation(), "cumulative_evaluator": check_cumulative_evaluator()}
        run = TrainingRun(config_path, preflight=True)
        run.warm_cache(0)
        backbone_before = {key: value.cpu().clone() for key, value in run.model.backbone.state_dict().items()}
        run.train_epoch(label="PreflightEpoch")
        checkpoint = output / "preflight_resume.pth.tar"
        run.save(checkpoint)
        expected_losses = run.train_epoch(label="PreflightEpoch")
        expected_parameters = copy.deepcopy(run.model.reconstruction.state_dict())
        expected_optimizer = copy.deepcopy(run.optimizer.state_dict())
        expected_progress = copy.deepcopy(run.progress)
        expected_rng = capture_rng()
        # Exercise reloading optimizer state tensors from CPU, as on a restart.
        run.optimizer = torch.optim.AdamW(run.model.reconstruction.parameters(), **config["trainer"]["optimizer"])
        run.load(checkpoint)
        actual_losses = run.train_epoch(label="PreflightEpoch")
        assert actual_losses == expected_losses
        assert_nested_equal(expected_parameters, run.model.reconstruction.state_dict())
        assert_nested_equal(expected_optimizer, run.optimizer.state_dict())
        assert_nested_equal(expected_progress, run.progress)
        assert_nested_equal(expected_rng, capture_rng())
        assert_nested_equal(backbone_before, run.model.backbone.state_dict())
        assert not (output / "latest.pth.tar").exists()
        report.update({"status": "passed", "protocol_id": run.protocol_id,
                       "recovery": {"next_epoch_loss_exact": True, "parameters_exact": True,
                                    "optimizer_exact": True, "progress_exact": True, "rng_exact": True},
                       "backbone_unchanged": True, "formal_checkpoint_not_created": True,
                       "next_epoch_losses": actual_losses,
                       "train_counts": run.protocol["train_counts"],
                       "test_counts": run.protocol["test_counts"],
                       "classes_by_task": run.groups})
        atomic_json(output / "preflight.json", report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
