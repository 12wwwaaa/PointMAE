"""Single-GPU sequential baseline, with task-end evaluation and epoch recovery."""

import argparse
import csv
import fcntl
import json
import logging
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import yaml

from datasets.custom_dataset import CustomDataset
from models.model_helper import ModelHelper
from models.reconstructions.masked_latent import masked_reconstruction_loss
from geometry_cl_utils import (atomic_json, atomic_torch, capture_rng, digest,
                               json_digest, project_scores, restore_rng, safe_auc, stage_summary)


ROOT = Path(__file__).resolve().parents[1]


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def logger_for(path):
    logger = logging.getLogger("geometry_cl")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    for handler in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s"))
        logger.addHandler(handler)
    return logger


def split_audit(config):
    train, test, groups, paths = [], [], [], []
    seen, all_train_files, prior_test = set(), set(), {}
    dataset_config = config["dataset"]
    for task, count in enumerate(dataset_config["task_num"], 1):
        suffix = "_" + "_".join(str(x) for x in dataset_config["task_num"]) + "_%d.json" % task
        tr_path = ROOT / (dataset_config["train_prefix"] + suffix)
        te_path = ROOT / (dataset_config["test_prefix"] + suffix)
        tr = CustomDataset(str(tr_path), dataset_config["data_dir"], True)
        te = CustomDataset(str(te_path), dataset_config["data_dir"], False)
        classes = sorted({row["clsname"] for row in tr.metas})
        files = {row["filename"] for row in tr.metas}
        if len(classes) != count or seen.intersection(classes) or len(files) != len(tr.metas):
            raise ValueError("Training split is not a disjoint class increment")
        if files.intersection(all_train_files) or any(row["label"] != 0 for row in tr.metas):
            raise ValueError("Training requires distinct normal-only clouds")
        all_train_files.update(files)
        seen.update(classes)
        current_test = {row["filename"]: row for row in te.metas}
        if (len(current_test) != len(te.metas) or {row["clsname"] for row in te.metas} != seen
                or any(current_test.get(name) != row for name, row in prior_test.items())
                or all_train_files.intersection(current_test)):
            raise ValueError("Invalid cumulative test split or train/test overlap")
        test_root = Path(dataset_config["data_dir"].replace("real3D_down", "Real3D-AD-PCD"))
        for row in te.metas:
            for key in ("filename", "maskname"):
                if row.get(key) and not (test_root / row[key]).is_file():
                    raise FileNotFoundError(test_root / row[key])
        prior_test = current_test
        train.append(tr)
        test.append(te)
        groups.append(classes)
        paths.extend((tr_path, te_path))
    return train, test, groups, paths


class TrainingRun:
    def __init__(self, config_path, preflight=False):
        self.config = yaml.safe_load(Path(config_path).read_text())
        if self.config["method"] != "sequential":
            raise ValueError("This entry point currently implements sequential learning only")
        self.output = ROOT / self.config["output_dir"]
        self.output.mkdir(parents=True, exist_ok=True)
        self.log = logger_for(self.output / ("preflight.log" if preflight else "train.log"))
        setup(self.config["seed"])
        self.train_sets, self.test_sets, self.groups, meta_paths = split_audit(self.config)
        source_paths = [ROOT / "tools/train_val_geometry_cl.py", ROOT / "tools/geometry_cl_utils.py",
                        ROOT / "models/backbones/pointmae_standard.py",
                        ROOT / "models/backbones/pointmae/pointmae.py",
                        ROOT / "models/reconstructions/masked_latent.py",
                        ROOT / "models/model_helper.py", ROOT / "datasets/custom_dataset.py",
                        ROOT / "utils/eval_helper.py"]
        checkpoint_path = ROOT / self.config["net"][0]["kwargs"]["checkpoint_path"]
        self.protocol = {"config": self.config, "torch": torch.__version__,
                         "checkpoint_sha256": digest(checkpoint_path),
                         "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
                         "meta_sha256": {str(p.relative_to(ROOT)): digest(p) for p in meta_paths},
                         "train_input_sha256": {
                             str(Path(ds.data_path) / row["filename"]): digest(Path(ds.data_path) / row["filename"])
                             for ds in self.train_sets for row in ds.metas},
                         "classes_by_task": self.groups,
                         "train_counts": [len(ds) for ds in self.train_sets],
                         "test_counts": [len(ds) for ds in self.test_sets],
                         "selection": "fixed task-end epoch, no test-based checkpoint selection",
                         "optimizer_policy": "AdamW with constant learning rate, carried across tasks",
                         "evaluation": "cumulative per-class object/point AUROC, no sign inversion",
                         "classification": "not trained or evaluated"}
        self.protocol_id = json_digest(self.protocol)
        protocol_path = self.output / "protocol.json"
        if protocol_path.exists():
            if json_digest(json.loads(protocol_path.read_text())) != self.protocol_id:
                raise ValueError("Existing run protocol differs; use a new output directory")
        else:
            atomic_json(protocol_path, self.protocol)
        self.model = ModelHelper(self.config["net"]).cuda().train()
        self.optimizer = torch.optim.AdamW(self.model.reconstruction.parameters(),
                                           **self.config["trainer"]["optimizer"])
        self.progress = {"task": 0, "epoch": 0, "global_step": 0, "phase": "train"}
        self.history = []
        self.cache = {}
        self.cache_key = json_digest({
            "backbone": self.config["net"][0], "pretrained": self.protocol["checkpoint_sha256"],
            "torch": torch.__version__,
            "sources": {key: value for key, value in self.protocol["source_sha256"].items()
                        if key.startswith("models/backbones/") or key == "datasets/custom_dataset.py"}
        })
        self.cache_dir = ROOT / self.config["cache_dir"] / self.cache_key[:16]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log.info("Protocol=%s seed=%d device=%s CUDA_VISIBLE_DEVICES=%s", self.protocol_id,
                      self.config["seed"], torch.cuda.get_device_name(), os.environ.get("CUDA_VISIBLE_DEVICES"))
        self.log.info("Classes=%s train=%s test=%s", self.groups,
                      self.protocol["train_counts"], self.protocol["test_counts"])

    def warm_cache(self, task):
        self.cache.clear()
        dataset = self.train_sets[task]
        for index, meta in enumerate(dataset.metas):
            input_hash = digest(Path(dataset.data_path) / meta["filename"])
            if input_hash != self.protocol["train_input_sha256"][str(Path(dataset.data_path) / meta["filename"])]:
                raise ValueError("Training cloud changed after protocol creation")
            identity = {"backbone": self.cache_key, "filename": meta["filename"], "sha256": input_hash}
            cache_path = self.cache_dir / (json_digest(identity) + ".pth")
            if cache_path.exists():
                entry = torch.load(cache_path, map_location="cpu")
                if entry["identity"] != identity:
                    raise ValueError("Feature cache identity mismatch")
            else:
                sample = dataset[index]
                with torch.no_grad():
                    output = self.model.backbone({"pointcloud": sample["pointcloud"].float().unsqueeze(0).cuda()})
                entry = {"identity": identity,
                         "features": {key: output[key].detach().cpu()
                                      for key in ("xyz_features", "center")}}
                atomic_torch(cache_path, entry)
            for value in entry["features"].values():
                if not torch.isfinite(value).all():
                    raise ValueError("Nonfinite cached features")
            self.cache[index] = entry["features"]
            self.log.info("Cache Task %d [%d/%d] %s", task + 1, index + 1, len(dataset), meta["filename"])

    def train_epoch(self, label="Epoch"):
        task = self.progress["task"]
        self.model.train()
        order = torch.randperm(len(self.train_sets[task])).tolist()
        losses = []
        started = time.perf_counter()
        for index in order:
            features = {key: value.cuda() for key, value in self.cache[index].items()}
            self.optimizer.zero_grad(set_to_none=True)
            output = self.model.reconstruction(features)
            loss = masked_reconstruction_loss(output)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.model.reconstruction.parameters(),
                                                  self.config["trainer"]["clip_max_norm"],
                                                  error_if_nonfinite=True)
            self.optimizer.step()
            self.progress["global_step"] += 1
            losses.append(loss.item())
        self.progress["epoch"] += 1
        self.log.info("Task %d %s: [%d/%d] Step: %d MaskedMSE=%.8f GradNorm=%.6f LR=%.6g Time=%.2fs",
                      task + 1, label, self.progress["epoch"], self.config["trainer"]["max_epoch"],
                      self.progress["global_step"], np.mean(losses), float(norm),
                      self.optimizer.param_groups[0]["lr"], time.perf_counter() - started)
        return losses

    def save(self, path=None):
        atomic_torch(path or self.output / "latest.pth.tar", {
            "version": 1, "protocol_id": self.protocol_id,
            "reconstruction": self.model.reconstruction.state_dict(),
            "optimizer": self.optimizer.state_dict(), "progress": dict(self.progress),
            "history": self.history, "rng": capture_rng(),
        })

    def load(self, path):
        state = torch.load(path, map_location="cpu")
        if state["version"] != 1 or state["protocol_id"] != self.protocol_id:
            raise ValueError("Checkpoint is incompatible with the current protocol")
        self.model.reconstruction.load_state_dict(state["reconstruction"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.progress = state["progress"]
        self.history = state["history"]
        restore_rng(state["rng"])
        self.log.info("Restored weights, optimizer and RNG: %s progress=%s", path, self.progress)

    def evaluate(self, task):
        self.model.eval()
        stage = task + 1
        dataset = self.test_sets[task]
        destination = self.output / ("eval_task_%d" % stage)
        destination.mkdir(parents=True, exist_ok=True)
        epoch_weights = self.output / ("task_%d_last.pth.tar" % stage)
        eval_identity = {"protocol": self.protocol_id, "checkpoint": digest(epoch_weights)}
        manifest_path = destination / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != eval_identity:
            raise ValueError("Evaluation cache belongs to different weights")
        atomic_json(manifest_path, eval_identity)
        rows = sorted(enumerate(dataset.metas), key=lambda pair: (pair[1]["clsname"], pair[1]["filename"]))
        per_class = {}
        masks, scores, labels, objects = [], [], [], []
        current = None

        def flush_class():
            if current is None:
                return
            values = {"obj-AUROC": safe_auc(labels, objects),
                      "pixel-AUROC": safe_auc(np.concatenate(masks), np.concatenate(scores)),
                      "test_clouds": len(labels)}
            per_class[current] = values
            self.log.info("Task %d Class %s obj-AUROC=%.6f pixel-AUROC=%.6f clouds=%d",
                          stage, current, values["obj-AUROC"], values["pixel-AUROC"], len(labels))
            masks.clear()
            scores.clear()
            labels.clear()
            objects.clear()

        for number, (index, meta) in enumerate(rows, 1):
            if current != meta["clsname"]:
                flush_class()
                current = meta["clsname"]
            sample_id = json_digest(meta)
            path = destination / (sample_id + ".npz")
            data_root = Path(dataset.data_path.replace("real3D_down", "Real3D-AD-PCD"))
            sources = [data_root / meta["filename"]]
            if meta.get("maskname"):
                sources.append(data_root / meta["maskname"])
            fingerprint = json_digest([{ "path": str(p), "size": p.stat().st_size,
                                         "mtime_ns": p.stat().st_mtime_ns} for p in sources])
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if str(saved["fingerprint"]) != fingerprint:
                        raise ValueError("Test source changed during evaluation")
                    point_scores, mask = saved["score"], saved["mask"]
            else:
                sample = dataset[index]
                with torch.no_grad():
                    output = self.model({"pointcloud": sample["pointcloud"].float().unsqueeze(0).cuda()})
                point_scores = project_scores(sample["pointcloud"].numpy(),
                                               output["center_idx"].cpu().numpy(),
                                               output["pred"].cpu().numpy(),
                                               self.config["evaluation"]["smooth_kernel"])
                mask = (np.asarray(sample["mask"]).reshape(-1) > 0).astype(np.uint8)
                if point_scores.shape != mask.shape or not np.isfinite(point_scores).all():
                    raise ValueError("Invalid projected test score")
                temporary = path.with_suffix(".npz.tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, score=point_scores, mask=mask, fingerprint=fingerprint)
                os.replace(str(temporary), str(path))
            masks.append(mask)
            scores.append(point_scores)
            labels.append(meta["label"])
            objects.append(float(point_scores.max()))
            if number % 10 == 0 or number == len(rows):
                self.log.info("Testing on Task %d: [%d/%d]", stage, number, len(rows))
        flush_class()
        result = stage_summary(per_class, self.groups, stage)
        result.update({"epoch": self.progress["epoch"], "global_step": self.progress["global_step"],
                       "checkpoint": str(epoch_weights.relative_to(ROOT)),
                       "protocol_id": self.protocol_id})
        atomic_json(self.output / ("metrics_task_%d.json" % stage), result)
        self.log.info("Task %d FINAL mean obj-AUROC=%.6f pixel-AUROC=%.6f old=%s new=%s",
                      stage, result["mean"]["obj-AUROC"], result["mean"]["pixel-AUROC"],
                      result["old"], result["new"])
        return result

    def write_summary(self):
        path = self.output / "stage_summary.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["stage", "evaluated_task", "obj-AUROC", "pixel-AUROC"])
            for stage in self.history:
                for task, values in stage["by_task"].items():
                    writer.writerow([stage["stage"], task, values["obj-AUROC"], values["pixel-AUROC"]])
                writer.writerow([stage["stage"], "all_seen", stage["mean"]["obj-AUROC"], stage["mean"]["pixel-AUROC"]])
        os.replace(str(temporary), str(path))

    def run(self, resume):
        latest = self.output / "latest.pth.tar"
        if latest.exists():
            if resume not in ("auto", "required"):
                raise ValueError("Run already has a checkpoint; use --resume auto")
            self.load(latest)
        elif resume == "required":
            raise FileNotFoundError(latest)
        else:
            self.save()
            self.log.info("Fresh reconstruction initialization; no C3DAD reconstruction checkpoint loaded")
        while self.progress["task"] < len(self.groups):
            task = self.progress["task"]
            if self.progress["phase"] == "train":
                self.log.info("Training on Task %d classes=%s", task + 1, self.groups[task])
                self.warm_cache(task)
                while self.progress["epoch"] < self.config["trainer"]["max_epoch"]:
                    self.train_epoch()
                    if self.progress["epoch"] % self.config["trainer"]["checkpoint_freq_epoch"] == 0:
                        self.save()
                        self.log.info("Checkpoint saved at Task %d epoch %d", task + 1, self.progress["epoch"])
                self.progress["phase"] = "evaluate"
                self.save(self.output / ("task_%d_last.pth.tar" % (task + 1)))
                self.save()
                self.cache.clear()
            result = self.evaluate(task)
            self.history.append(result)
            self.write_summary()
            self.progress.update(task=task + 1, epoch=0, phase="train" if task + 1 < len(self.groups) else "done")
            self.save()
            self.log.info("Task %d COMPLETE. Latest checkpoint=%s", task + 1, latest)
        self.write_summary()
        atomic_json(self.output / "complete.json", {"protocol_id": self.protocol_id, "history": self.history})
        self.log.info("ALL FOUR TASKS COMPLETE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", choices=("auto", "none", "required"), default="auto")
    args = parser.parse_args()
    os.chdir(ROOT)
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    output = ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "training.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = TrainingRun(config_path)
        preflight_path = output / "preflight.json"
        preflight = json.loads(preflight_path.read_text())
        if preflight.get("status") != "passed" or preflight.get("protocol_id") != run.protocol_id:
            raise RuntimeError("A matching successful preflight is required")
        atomic_json(output / "process.json", {"pid": os.getpid(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")})
        try:
            run.run(args.resume)
        except Exception:
            run.log.exception("Training failed; last atomic checkpoint remains available")
            raise


if __name__ == "__main__":
    main()
