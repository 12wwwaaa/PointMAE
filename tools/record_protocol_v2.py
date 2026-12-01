"""Freeze the actual task split, source versions and environment before a paired run."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import torch
import yaml

experiment = Path(__file__).resolve().parents[1] / "experiments/real3d_ewc_v2"
repository = experiment.parents[1]
config = yaml.safe_load((experiment / "config.yaml").read_text())
control = yaml.safe_load((experiment / "config_control.yaml").read_text())
expected_control = json.loads(json.dumps(config))
expected_control["trainer"]["ewc_lambda"] = 0.0
for section, name in [("saver", "save_dir"), ("saver", "log_dir"), ("evaluator", "save_dir")]:
    expected_control[section][name] = config[section][name].rstrip("/") + "_control/"
assert control == expected_control, "Paired configurations differ beyond EWC/output paths"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


suffix = "_" + "_".join(map(str, config["dataset"]["task_num"]))
tasks = []
seen = set()
dataset_hashes = {}
for task in range(1, len(config["dataset"]["task_num"]) + 1):
    sets = {}
    counts = {}
    for name in ("train", "test"):
        path = (experiment / (config["dataset"][name]["meta_file"] + suffix + "_%d.json" % task)).resolve()
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        sets[name] = {row["clsname"] for row in rows}
        counts[name] = len(rows)
        dataset_hashes[str(path.relative_to(repository))] = digest(path)
    assert not sets["train"] & seen, "Training classes overlap across tasks"
    assert len(sets["train"]) == config["dataset"]["task_num"][task - 1]
    seen |= sets["train"]
    assert sets["test"] == seen, "Test set is not cumulative over all seen classes"
    tasks.append({"task": task, "train_classes": sorted(sets["train"]),
                  "test_classes": sorted(sets["test"]), "samples": counts})
files = subprocess.check_output(["git", "ls-files"], cwd=repository, text=True).splitlines()
files += ["tools/train_val_ewc_v2.py", "tools/ewc_utils_v2.py"]
hashes = {name: digest(repository / name) for name in files if name.endswith(".py")}
recovery = torch.load(experiment / "checkpoints_ewc_v2_3_3_3_3_recovery/smoke/latest_v2.pth.tar", map_location="cpu")
assert recovery["task_id"] == 2 and recovery["phase"] == "boundary"
for name, value in recovery["source_hashes"].items():
    assert hashes[name] == value, "Source changed after recovery verification: " + name
pretrained = (experiment / config["net"][0]["kwargs"]["checkpoint_path"]).resolve()
manifest = {
    "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip(),
    "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
    "tasks": tasks, "source_sha256": hashes, "dataset_json_sha256": dataset_hashes,
    "pretrained_sha256": digest(pretrained), "gpu": 0,
    "config": config, "control_config": control,
    "comparison": "same v2 pipeline: lambda 0 versus 1000; source implementation control, not certified paper reproduction",
    "known_limitations": ["Repository RPP final loss is detached; retained in both arms",
                          "Lazy KAA checkpoint buffers restored in both arms",
                          "Reconstruction-gradient-square proxy is not exact likelihood Fisher",
                          "Single seed and category order; no statistical improvement claim",
                          "Report fixed last checkpoints and test-selected best separately"]}
destination = experiment / "protocol_v2.json"
destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
(experiment / "environment_v2.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
print("PROTOCOL_VERIFIED", json.dumps(tasks, ensure_ascii=False))
