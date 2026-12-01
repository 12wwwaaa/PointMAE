"""Task 1 comparison of three scoring methods with a shared frozen backbone."""

import argparse
import copy
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from datasets.custom_dataset import CustomDataset
from geometry_cl_utils import atomic_json, atomic_torch, digest, mean_metrics, project_scores, safe_auc
from models.model_helper import ModelHelper
from models.reconstructions.masked_latent import masked_reconstruction_loss
from train_val_geometry_cl import ROOT, setup


METHODS = ("reconstruction", "defect_margin", "nearest_neighbor")
MARGIN = 1.0
MARGIN_WEIGHT = 0.01
BANK_PER_CLOUD = 2048


def deform(points, rng, sign):
    """Apply a smooth displacement on a small patch along a PCA normal."""
    origin = points[rng.randint(len(points))]
    squared = np.sum((points - origin) ** 2, axis=1)
    radius_index = max(31, int(0.03 * len(points)))
    radius_squared = np.partition(squared, radius_index)[radius_index]
    mask = squared < radius_squared
    if radius_squared <= 0 or mask.sum() < 4:
        raise ValueError("Degenerate deformation neighborhood")
    patch = points[mask].astype(np.float64)
    patch -= patch.mean(axis=0)
    values, vectors = np.linalg.eigh(patch.T @ patch)
    if values[1] <= 0:
        raise ValueError("Cannot estimate a surface normal")
    normal = vectors[:, 0]
    normal *= 1 if normal[np.argmax(np.abs(normal))] >= 0 else -1
    weights = (1.0 - squared[mask] / radius_squared) ** 2
    changed = points.copy()
    changed[mask] += (sign * 0.20 * np.sqrt(radius_squared) * weights[:, None] * normal).astype(points.dtype)
    return changed, mask


@torch.no_grad()
def encode(backbone, points):
    output = backbone({"pointcloud": torch.from_numpy(points).float().unsqueeze(0).cuda()})
    return {key: output[key].cpu() for key in ("xyz_features", "center", "center_idx")}


def on_gpu(features):
    return {key: features[key].cuda() for key in ("xyz_features", "center")}


def patch_positions(features, mask):
    return torch.from_numpy(mask[features["center_idx"].numpy().reshape(-1)]).reshape(1, -1).cuda()


def make_pair(backbone, points, features, rng, sign):
    altered, mask = deform(points, rng, sign)
    altered_features = encode(backbone, altered)
    clean_patch = patch_positions(features, mask)
    altered_patch = patch_positions(altered_features, mask)
    if min(int(clean_patch.sum()), int(altered_patch.sum())) < 4:
        raise ValueError("Too few sampled tokens inside the matched source region")
    return on_gpu(altered_features), clean_patch, altered_patch


def patch_mean(output, patch):
    selected = patch & output["loss_mask"]
    if not selected.any():
        raise ValueError("Random training mask missed the deformation region")
    return output["pred"].squeeze(1)[selected].mean()


def point_ranking_penalty(output, defect_patch):
    scores = output["pred"].squeeze(1)
    visible_to_loss = output["loss_mask"]
    defect = scores[visible_to_loss & defect_patch]
    background = scores[visible_to_loss & ~defect_patch]
    if not defect.numel() or not background.numel():
        raise ValueError("Point ranking requires both defect and background targets")
    # Negative scores are sorted to evaluate all pairs without a dense matrix.
    normal = background.sort().values
    threshold = defect - MARGIN
    # Exact hinge ties have zero gradient, as in torch.relu.
    start = torch.searchsorted(normal, threshold, right=True)
    # PyTorch 1.13 implements deterministic floating-point cumsum on CPU.
    prefix = F.pad(normal.cpu().cumsum(0), (1, 0)).to(normal.device)
    hinge_sum = prefix[-1] - prefix[start] - threshold * (normal.numel() - start)
    return (hinge_sum.clamp_min(0) / normal.numel()).mean()


def train(decoders, records, config, epochs, output, penalty_mode):
    settings = config["trainer"]
    optimizers = [torch.optim.AdamW(model.parameters(), **settings["optimizer"]) for model in decoders]
    order_rng = np.random.RandomState(config["seed"])
    mask_rng = torch.Generator(device="cuda").manual_seed(config["seed"])
    for epoch in range(1, epochs + 1):
        totals = np.zeros(3)
        for index in order_rng.permutation(len(records)):
            clean, variants = records[index]
            altered, clean_patch, altered_patch = variants[(epoch - 1) % len(variants)]
            count = clean["xyz_features"].shape[-1]
            targets = torch.randperm(count, device="cuda", generator=mask_rng)[:count // decoders[0].folds]
            targets = targets.unsqueeze(0)
            for branch, (model, optimizer) in enumerate(zip(decoders, optimizers)):
                optimizer.zero_grad(set_to_none=True)
                normal_output = model(clean, target_indices=targets)
                loss = masked_reconstruction_loss(normal_output)
                totals[branch] += loss.detach().item()
                if branch == 1:
                    defect_output = model(altered, target_indices=targets)
                    if penalty_mode == "point_ranking":
                        penalty = point_ranking_penalty(defect_output, altered_patch)
                    else:
                        penalty = F.relu(MARGIN + patch_mean(normal_output, clean_patch)
                                         - patch_mean(defect_output, altered_patch))
                    totals[2] += penalty.detach().item()
                    loss = loss + MARGIN_WEIGHT * penalty
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_max_norm"],
                                               error_if_nonfinite=True)
                optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print("Epoch %d/%d clean_mse=%.6f margin_clean_mse=%.6f margin=%.6f"
                  % (epoch, epochs, *(totals / len(records))), flush=True)
        if epoch % 100 == 0 or epoch == epochs:
            atomic_torch(output / "weights.pth", {
                "epoch": epoch, **{name: model.state_dict() for name, model in zip(METHODS, decoders)}
            })


@torch.no_grad()
def score_cloud(points, features, decoders, bank, kernel):
    gpu_features = on_gpu(features)
    tokens = gpu_features["xyz_features"][0].T
    nearest = torch.cat([torch.cdist(chunk, bank).min(dim=1).values for chunk in tokens.split(256)])
    token_scores = [model(gpu_features)["pred"] for model in decoders] + [nearest]
    return {
        name: project_scores(points, features["center_idx"].numpy(), scores.cpu().numpy(), kernel)
        for name, scores in zip(METHODS, token_scores)
    }


def evaluate(rows_by_class, decoders, bank, kernel, progress):
    for decoder in decoders:
        decoder.eval()
    per_class = {name: {} for name in METHODS}
    for clsname, samples in rows_by_class.items():
        labels, masks = [], []
        scores = {name: [] for name in METHODS}
        for index, (points, features, mask, label) in enumerate(samples, 1):
            cloud_scores = score_cloud(points, features, decoders, bank, kernel)
            for name in METHODS:
                scores[name].append(cloud_scores[name])
            masks.append(mask)
            labels.append(label)
            if index % 20 == 0:
                print("%s %s %d clouds" % (progress, clsname, index), flush=True)
        flat_mask = np.concatenate(masks)
        for name in METHODS:
            per_class[name][clsname] = {
                "obj-AUROC": safe_auc(labels, [cloud.max() for cloud in scores[name]]),
                "pixel-AUROC": safe_auc(flat_mask, np.concatenate(scores[name])),
            }
        print(progress, clsname, {name: per_class[name][clsname] for name in METHODS}, flush=True)
    return {name: {"per_class": per_class[name], "mean": mean_metrics(list(per_class[name].values()))}
            for name in METHODS}


def read_sample(dataset, index):
    sample = dataset[index]
    points = sample["pointcloud"].contiguous().numpy()
    return points, np.asarray(sample["mask"]).reshape(-1) > 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--penalty-mode", choices=("patch_margin", "point_ranking"), default="patch_margin")
    parser.add_argument("--real-test", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    config = yaml.safe_load(args.config.read_text())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    setup(config["seed"])
    dataset_config = config["dataset"]
    suffix = "_" + "_".join(map(str, dataset_config["task_num"])) + "_1.json"
    train_meta = ROOT / (dataset_config["train_prefix"] + suffix)
    test_meta = ROOT / (dataset_config["test_prefix"] + suffix)
    dataset = CustomDataset(str(train_meta), dataset_config["data_dir"], True)
    assert all(row["label"] == 0 for row in dataset.metas)
    classes = sorted({row["clsname"] for row in dataset.metas})
    ordered = {name: sorted((i for i, row in enumerate(dataset.metas) if row["clsname"] == name),
                            key=lambda i: dataset.metas[i]["filename"]) for name in classes}
    fit = [i for indices in ordered.values() for i in indices[:-1]]
    dev = [indices[-1] for indices in ordered.values()]
    assert len(fit) == 9 and len(dev) == 3
    atomic_json(output / "protocol.json", {
        "config": config, "seed": config["seed"], "epochs": args.epochs,
        "fit": [dataset.metas[i] for i in fit], "development": [dataset.metas[i] for i in dev],
        "train_meta_sha256": digest(train_meta), "test_meta_sha256": digest(test_meta),
        "backbone_checkpoint_sha256": digest(ROOT / config["net"][0]["kwargs"]["checkpoint_path"]),
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (
            Path(__file__).resolve(), ROOT / "tools/geometry_cl_utils.py",
            ROOT / "models/backbones/pointmae_standard.py", ROOT / "models/reconstructions/masked_latent.py",
        )},
        "deformation": {"radius_quantile": 0.03, "amplitude_over_radius": 0.20,
                        "train_variants_per_cloud": 2, "dev_variants_per_cloud": 4},
        "margin": MARGIN, "margin_weight": MARGIN_WEIGHT, "bank_per_cloud": BANK_PER_CLOUD,
        "penalty_mode": args.penalty_mode,
        "real_test": args.real_test,
    })
    model = ModelHelper(config["net"]).cuda().eval()
    decoders = [model.reconstruction.train(), copy.deepcopy(model.reconstruction).train()]
    train_rng, dev_rng, bank_rng = (np.random.RandomState(seed) for seed in (314, 2718, 42))
    records, bank_parts = [], []
    for index in fit:
        points, _ = read_sample(dataset, index)
        features = encode(model.backbone, points)
        tokens = features["xyz_features"][0].T
        bank_parts.append(tokens[bank_rng.choice(len(tokens), BANK_PER_CLOUD, replace=False)])
        variants = [make_pair(model.backbone, points, features, train_rng, sign) for sign in (-1, 1)]
        records.append((on_gpu(features), variants))
        print("Prepared fit cloud %d/%d" % (len(records), len(fit)), flush=True)
    bank = torch.cat(bank_parts).cuda().contiguous()
    train(decoders, records, config, args.epochs, output, args.penalty_mode)
    records.clear()

    def development_samples(index):
        points, mask = read_sample(dataset, index)
        yield points, encode(model.backbone, points), mask, 0
        for sign in (-1, 1, -1, 1):
            changed, defect_mask = deform(points, dev_rng, sign)
            yield changed, encode(model.backbone, changed), defect_mask, 1

    kernel = config["evaluation"]["smooth_kernel"]
    development = {dataset.metas[i]["clsname"]: development_samples(i) for i in dev}
    def evaluate_split(samples, split):
        metrics = evaluate(samples, decoders, bank, kernel, split)
        if args.penalty_mode == "point_ranking":
            metrics["point_ranking"] = metrics.pop("defect_margin")
        return metrics

    report = {"development": evaluate_split(development, "development")}
    atomic_json(output / "development.json", report["development"])
    if args.real_test:
        test = CustomDataset(str(test_meta), dataset_config["data_dir"], False)
        if set(row["filename"] for row in test.metas) & set(row["filename"] for row in dataset.metas):
            raise ValueError("Train/test filename overlap")
        if set(row["clsname"] for row in test.metas) != set(classes):
            raise ValueError("Unexpected test classes")

        def test_samples(name):
            for index, entry in enumerate(test.metas):
                if entry["clsname"] == name:
                    points, mask = read_sample(test, index)
                    yield points, encode(model.backbone, points), mask, entry["label"]

        report["real_test"] = evaluate_split({name: test_samples(name) for name in classes}, "real_test")
    atomic_json(output / "results.json", report)
    print("TASK 1 PILOT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
