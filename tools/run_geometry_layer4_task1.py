"""One-factor Task 1 diagnostic against the archived layer-12 baseline."""

import copy
import fcntl
import json
import os
from pathlib import Path
import tempfile

import yaml

from train_val_geometry_cl import ROOT, TrainingRun


def main():
    os.chdir(ROOT)
    baseline_config = ROOT / "experiments/real3d_geometry_cl/config.sequential.yaml"
    config = yaml.safe_load(baseline_config.read_text())
    baseline_dir = ROOT / config["output_dir"]
    reference = json.loads((baseline_dir / "protocol.json").read_text())
    if config != reference["config"] or config["net"][0]["kwargs"]["feature_layers"] != [11]:
        raise ValueError("Expected the archived layer-12 configuration")
    config["net"][0]["kwargs"]["feature_layers"] = [3]
    config["output_dir"] = "experiments/real3d_geometry_cl/runs/layer4_task1_seed42_v1"
    output_dir = ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training.lock").open("a+") as lock, tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml"
    ) as config_file:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yaml.safe_dump(config, config_file)
        config_file.flush()
        run = TrainingRun(config_file.name)
        expected = copy.deepcopy(reference)
        expected["config"] = config
        if run.protocol != expected:
            raise ValueError("Reference data, sources, or environment differ")
        run.log.info("Task 1 only: layer 4 versus archived layer 12")
        run.groups = run.groups[:1]
        run.run("auto")


if __name__ == "__main__":
    main()
