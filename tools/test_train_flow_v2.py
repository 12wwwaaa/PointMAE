"""CPU integration: existing training loop versus v2 with EWC disabled.

Uses both real train_one_epoch functions, DDP, RPP, clipping and optimizers;
the small network is a control-flow regression, not a benchmark replication.
"""
import copy
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from easydict import EasyDict

sys.path.insert(0, str(Path(__file__).parent))
from tools import train_val as baseline
from tools import train_val_ewc_v2 as variant
from utils.ConstrainedSGD import ConstrainedSGD


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(3, 3)
        self.reconstruction = torch.nn.Linear(3, 2)

    def forward(self, batch):
        return {"pred": self.reconstruction(self.backbone(batch["x"])),
                "target": batch["target"]}


class Criterion:
    weight = 1.0

    def __call__(self, outputs):
        return torch.nn.functional.mse_loss(outputs["pred"], outputs["target"])


class Writer:
    def add_scalar(self, *args):
        pass

    def flush(self):
        pass


class FlowTest(unittest.TestCase):
    def test_lambda_zero_matches_baseline_for_both_task_optimizers(self):
        config = EasyDict({"current_task": 1, "trainer": {
            "print_freq_step": 1, "max_epoch": 2, "clip_max_norm": 0.1,
            "use_kl_loss": True, "kl_loss_weight": 0.01,
            "adversarial_epsilon": 0.1, "adversarial_xi": 1e-6,
            "adversarial_steps": 2}})
        baseline.config = variant.config = config
        variant.args = SimpleNamespace(smoke=False)
        torch.manual_seed(391)
        initial = Model().state_dict()
        teacher_initial = Model().state_dict()
        batches = [{"x": torch.randn(1, 3), "target": torch.randn(1, 2)} for _ in range(2)]
        for later_task in (False, True):
            with self.subTest(later_task=later_task):
                results = []
                for module in (baseline, variant):
                    model, teacher = DDP(Model(), find_unused_parameters=True), DDP(Model(), find_unused_parameters=True)
                    model.module.load_state_dict(initial)
                    teacher.module.load_state_dict(teacher_initial)
                    if later_task:
                        optimizer = ConstrainedSGD(model.module.reconstruction.named_parameters(), lr=1)
                    else:
                        optimizer = torch.optim.AdamW(model.module.reconstruction.parameters(), lr=1e-4)
                    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=800)
                    torch.manual_seed(821)
                    params = (copy.deepcopy(batches), model, optimizer, scheduler, 0, 0,
                              Writer(), {"mse": Criterion()}, ["backbone"], teacher,
                              None, ["reconstruction"], not later_task)
                    if module is variant:
                        # A populated EWC state must be an exact no-op at lambda=0.
                        state = {"fisher": {"reconstruction.weight": torch.ones_like(model.module.reconstruction.weight)},
                                 "anchor": {"reconstruction.weight": torch.zeros_like(model.module.reconstruction.weight)}}
                        module.train_one_epoch(*params, ewc_state=state, ewc_lambda=0)
                    else:
                        module.train_one_epoch(*params)
                    results.append({k: v.clone() for k, v in model.state_dict().items()})
                for name in results[0]:
                    torch.testing.assert_close(results[0][name], results[1][name], atol=0, rtol=0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        dist.init_process_group("gloo", init_method=Path(folder, "dist").as_uri(), rank=0, world_size=1)
        try:
            result = unittest.main(verbosity=2, exit=False)
        finally:
            dist.destroy_process_group()
        sys.exit(0 if result.result.wasSuccessful() else 1)
