"""Check dense attention equivalence and frozen backbone output contracts."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from models.backbones.pointmae_standard import FrozenStandardPointMAE, StandardAttention


def check_attention():
    torch.manual_seed(20261118)
    attention = StandardAttention(24, 3, qkv_bias=True, query_chunk=7).double().eval()
    x = torch.randn(2, 19, 24, dtype=torch.float64, requires_grad=True)
    actual = attention(x)
    qkv = attention.qkv(x).reshape(2, 19, 3, 3, 8).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    weights = ((q @ k.transpose(-2, -1)) * attention.scale).softmax(dim=-1)
    expected = attention.proj((weights @ v).transpose(1, 2).reshape(2, 19, 24))
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    probe = torch.randn_like(actual)
    targets = (x,) + tuple(attention.parameters())
    actual_grad = torch.autograd.grad((actual * probe).sum(), targets, retain_graph=True)
    expected_grad = torch.autograd.grad((expected * probe).sum(), targets)
    for first, second in zip(actual_grad, expected_grad):
        torch.testing.assert_close(first, second, rtol=1e-9, atol=1e-11)
    return {"forward_max_abs_error": (actual - expected).abs().max().item(),
            "gradients_match": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pointcloud", required=True)
    parser.add_argument("--groups", type=int, default=1024)
    parser.add_argument("--query-chunk", type=int, default=256)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = {"attention": check_attention(), "groups": args.groups,
              "torch": torch.__version__, "checkpoint": str(Path(args.checkpoint).resolve()),
              "pointcloud": str(Path(args.pointcloud).resolve())}
    import open3d as o3d
    points = np.asarray(o3d.io.read_point_cloud(args.pointcloud).points).copy()
    if len(points) == 0:
        raise ValueError("Empty input cloud")
    model = FrozenStandardPointMAE(
        args.checkpoint, num_group=args.groups, query_chunk=args.query_chunk
    ).cuda()
    model.train()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    inputs = {"pointcloud": torch.from_numpy(points).float().unsqueeze(0).cuda()}
    rng_before = torch.get_rng_state().clone()
    cuda_rng_before = torch.cuda.get_rng_state().clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = model(inputs)
    torch.cuda.synchronize()
    report["forward_seconds"] = time.perf_counter() - start
    report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2
    report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024 ** 2
    assert torch.equal(rng_before, torch.get_rng_state())
    assert torch.equal(cuda_rng_before, torch.cuda.get_rng_state())
    assert result["xyz_features"].shape == (1, 384, args.groups)
    assert result["center"].shape == (1, args.groups, 3)
    assert result["ori_idx"].shape == (1, args.groups, 128)
    assert result["center_idx"].shape == (1, args.groups)
    for key, value in result.items():
        assert torch.isfinite(value).all(), key
        assert not value.requires_grad, key
    indices = result["center_idx"].long()
    assert indices.min() >= 0 and indices.max() < len(points)
    neighbors = result["ori_idx"].long()
    assert neighbors.min() >= 0 and neighbors.max() < len(points)
    centered = inputs["pointcloud"] - inputs["pointcloud"].mean(dim=1, keepdim=True)
    torch.testing.assert_close(result["center"], centered[0, indices[0]].unsqueeze(0))
    again = model(inputs)
    for key in result:
        torch.testing.assert_close(result[key], again[key], rtol=0, atol=0)
    for key, value in model.state_dict().items():
        assert torch.equal(before[key], value.cpu()), key
    report.update({"status": "passed", "load": model.load_report,
                   "shapes": {key: list(value.shape) for key, value in result.items()},
                   "input_points": len(points), "repeat_exact": True,
                   "state_unchanged": True, "rng_unchanged": True,
                   "device": torch.cuda.get_device_name(),
                   "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in (Path(__file__),
                                                  Path("models/backbones/pointmae_standard.py"),
                                                  Path("models/backbones/pointmae/pointmae.py"))}})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
