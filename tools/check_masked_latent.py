"""Mechanism checks and brief real-cloud optimization; no test-set evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from models.model_helper import ModelHelper
from models.reconstructions.masked_latent import MaskedLatentReconstructor, masked_reconstruction_loss


def tensor_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def assert_state_equal(expected, model):
    for key, value in model.state_dict().items():
        assert torch.equal(expected[key], value.detach().cpu()), key


def check_mechanism():
    torch.manual_seed(20261118)
    model = MaskedLatentReconstructor(
        inplanes=24, hidden_dim=32, nhead=4, num_latents=5,
        latent_depth=1, decoder_depth=1, feedforward_dim=64, folds=3
    ).eval()
    inputs = {"xyz_features": torch.randn(2, 24, 13), "center": torch.randn(2, 13, 3)}
    targets = torch.tensor([[0, 3, 6, 9], [1, 4, 7, 10]])
    with torch.no_grad():
        reference = model(inputs, target_indices=targets)
        changed_features = inputs["xyz_features"].clone()
        changed_features.scatter_add_(2, targets.unsqueeze(1).expand(-1, 24, -1),
                                      torch.full((2, 24, 4), 100.0))
        changed = model({**inputs, "xyz_features": changed_features}, target_indices=targets)
        torch.testing.assert_close(reference["feature_rec"], changed["feature_rec"], rtol=0, atol=0)
        assert not torch.equal(reference["pred"], changed["pred"])
        visible_changed = inputs["xyz_features"] + 10 * (~reference["loss_mask"]).unsqueeze(1)
        context_response = model({**inputs, "xyz_features": visible_changed}, target_indices=targets)
        assert not torch.allclose(reference["feature_rec"], context_response["feature_rec"])
        old_state = tensor_state(model)
        rng = torch.get_rng_state().clone()
        first = model(inputs)
        model({"xyz_features": inputs["xyz_features"] * 3, "center": inputs["center"] - 1})
        repeated = model(inputs)
        for key in first:
            torch.testing.assert_close(first[key], repeated[key], rtol=0, atol=0)
        assert first["loss_mask"].all()
        reversed_output = model({key: value.flip(0) for key, value in inputs.items()})
        for key in first:
            torch.testing.assert_close(first[key], reversed_output[key].flip(0), rtol=0, atol=0)
        token_order = torch.randperm(
            inputs["center"].shape[1], generator=torch.Generator().manual_seed(42)
        )
        permuted_inputs = {
            "xyz_features": inputs["xyz_features"][:, :, token_order],
            "center": inputs["center"][:, token_order, :],
        }
        permuted_output = model(permuted_inputs)
        for key in ("feature_rec", "feature_align", "pred", "loss_mask"):
            torch.testing.assert_close(
                first[key][:, :, token_order] if first[key].ndim == 3 else first[key][:, token_order],
                permuted_output[key], rtol=1e-5, atol=1e-6,
            )
        assert torch.equal(rng, torch.get_rng_state())
        assert_state_equal(old_state, model)
        assert not list(model.named_buffers())
        changed_targets = targets.clone()
        changed_targets[:, 1] = changed_targets[:, 0]
        try:
            model(inputs, target_indices=changed_targets)
        except ValueError:
            pass
        else:
            raise AssertionError("Duplicate mask indices were accepted")
    model.train()
    random_mask = model(inputs)["loss_mask"]
    assert torch.all(random_mask.sum(dim=1) == 13 // 3)
    output = model(inputs, target_indices=targets)
    loss = masked_reconstruction_loss(output)
    manual = ((output["feature_rec"] - inputs["xyz_features"]).square().mean(dim=1)
              .gather(1, targets).mean())
    torch.testing.assert_close(loss, manual)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    return {"masked_feature_copy_path_absent": True, "context_affects_predictions": True,
            "eval_all_tokens_covered": True, "uneven_fold_size_checked": True,
            "sample_history_independent": True, "batch_order_independent": True,
            "persistent_buffers": 0,
            "eval_rng_unchanged": True, "masked_loss_checked": True,
            "random_training_mask_checked": True, "all_parameter_gradients_finite": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pointcloud", required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("steps must be positive")
    report = {"mechanism": check_mechanism(), "seed": 20261118, "torch": torch.__version__}
    torch.manual_seed(20261118)
    torch.cuda.manual_seed_all(20261118)
    config = yaml.safe_load(Path(args.config).read_text())
    model = ModelHelper(config["net"]).cuda().train()
    import open3d as o3d
    points = np.asarray(o3d.io.read_point_cloud(args.pointcloud).points).copy()
    inputs = {"pointcloud": torch.from_numpy(points).float().unsqueeze(0).cuda()}
    torch.cuda.reset_peak_memory_stats()
    features = model.backbone(inputs)
    assert not model.backbone.training
    assert not features["xyz_features"].requires_grad
    before_backbone = tensor_state(model.backbone)
    before_reconstruction = tensor_state(model.reconstruction)
    parameters = list(model.reconstruction.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=1e-4)
    indices = torch.arange(0, features["xyz_features"].shape[-1], 4, device="cuda").unsqueeze(0)
    losses = []
    started = time.perf_counter()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        output = model.reconstruction(features, target_indices=indices)
        loss = masked_reconstruction_loss(output)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        assert all(p.grad is None for p in model.backbone.parameters())
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        print("step={} masked_mse={:.8f}".format(step + 1, losses[-1]), flush=True)
    with torch.no_grad():
        final_loss = masked_reconstruction_loss(
            model.reconstruction(features, target_indices=indices)
        ).item()
    assert final_loss < losses[0], (losses[0], final_loss)
    assert_state_equal(before_backbone, model.backbone)
    assert any(not torch.equal(before_reconstruction[key], value.detach().cpu())
               for key, value in model.reconstruction.state_dict().items())
    model.eval()
    before_eval = tensor_state(model.reconstruction)
    rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone()
    with torch.no_grad():
        output = model.reconstruction(features)
        again = model.reconstruction(features)
    for key in output:
        torch.testing.assert_close(output[key], again[key], rtol=0, atol=0)
        assert torch.isfinite(output[key]).all()
    assert output["loss_mask"].all()
    assert output["feature_rec"].shape == features["xyz_features"].shape
    assert output["pred"].shape == (1, 1, features["xyz_features"].shape[-1])
    assert torch.equal(rng, torch.get_rng_state()) and torch.equal(cuda_rng, torch.cuda.get_rng_state())
    assert_state_equal(before_eval, model.reconstruction)
    assert_state_equal(before_backbone, model.backbone)
    # Exercise ModelHelper's dictionary merge with the new decoder as well.
    with torch.no_grad():
        end_to_end = model(inputs)
    torch.testing.assert_close(end_to_end["pred"], output["pred"], rtol=0, atol=0)
    torch.cuda.synchronize()
    report.update({"status": "passed", "config": config,
                   "pointcloud": str(Path(args.pointcloud).resolve()), "input_points": len(points),
                   "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-4},
                   "steps": args.steps, "masked_mse_before_each_step": losses,
                   "masked_mse_after_last_step": final_loss,
                   "trainable_parameters": sum(p.numel() for p in parameters),
                   "backbone_frozen_and_unchanged": True, "end_to_end_matches_cached_features": True,
                   "eval_repeat_exact": True, "eval_state_unchanged": True,
                   "shapes": {key: list(value.shape) for key, value in output.items()},
                   "seconds_training_and_checks": time.perf_counter() - started,
                   "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
                   "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024 ** 2,
                   "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in (Path(__file__), Path(args.config),
                                                  Path("models/reconstructions/masked_latent.py"),
                                                  Path("models/backbones/pointmae_standard.py"))},
                   "interpretation": "Single training-cloud mechanism and optimization checks only; no test metrics."})
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
