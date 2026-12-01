import os
import tempfile
import unittest
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tools.ewc_utils_v2 import (add_ewc_gradients, estimate_importance, capture_rng,
                                restore_rng, atomic_save, load_model_state)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.5, -0.3]))
        self.unused = torch.nn.Parameter(torch.tensor([0.1]))
        self.child = torch.nn.Dropout(0.2)

    def forward(self, batch):
        return (batch * self.weight).sum()


class Loss:
    weight = 1.0

    def __call__(self, output):
        return output.square()


class Tests(unittest.TestCase):
    def test_lazy_kaa_buffers_are_restored_strictly(self):
        model = Toy()
        model.register_buffer("S", None)
        source = dict(model.state_dict(), S=torch.tensor([[1.0, 2.0]]))
        load_model_state(model, source)
        torch.testing.assert_close(model.S, source["S"], atol=0, rtol=0)
        with self.assertRaises(RuntimeError):
            load_model_state(model, dict(source, unexpected=torch.ones(1)))

    def test_manual_gradient_matches_autograd_including_unused_parameter(self):
        model = Toy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        state = {"fisher": {n: torch.ones_like(p) * 0.4 for n, p in model.named_parameters()},
                 "anchor": {n: torch.zeros_like(p) for n, p in model.named_parameters()}}
        expected_loss = model(torch.tensor([1.0, 2.0])).square()
        expected_loss = expected_loss + 3 * sum((state["fisher"][n] * p.square()).sum()
                                             for n, p in model.named_parameters())
        expected = torch.autograd.grad(expected_loss, tuple(model.parameters()))
        model(torch.tensor([1.0, 2.0])).square().backward()
        stats = add_ewc_gradients(model, optimizer, state, 3)
        for param, grad in zip(model.parameters(), expected):
            torch.testing.assert_close(param.grad, grad)
        self.assertGreater(stats["grad_norm"], 0)

    def test_zero_lambda_does_not_create_or_change_gradients(self):
        model = Toy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model(torch.tensor([1.0, 2.0])).backward()
        before = model.weight.grad.clone()
        add_ewc_gradients(model, optimizer, {"fisher": {}}, 0)
        torch.testing.assert_close(before, model.weight.grad)
        self.assertIsNone(model.unused.grad)

    def test_estimator_mean_accumulation_modes_rng_and_existing_gradients(self):
        model = Toy()
        model.train()
        model.child.eval()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        data = [torch.tensor([1.0, 2.0]), torch.tensor([2.0, -1.0])]
        loader = DataLoader(data, batch_size=1, shuffle=True)
        expected = sum((2 * (x * model.weight.detach()).sum() * x).square()
                       for x in data) / len(data)
        model.weight.grad = torch.tensor([7.0, 8.0])
        rng = capture_rng()
        state = estimate_importance(model, loader, {"loss": Loss()}, optimizer)
        torch.testing.assert_close(state["fisher"]["weight"], expected)
        torch.testing.assert_close(model.weight.grad, torch.tensor([7.0, 8.0]))
        self.assertTrue(model.training)
        self.assertFalse(model.child.training)
        after = (random.random(), np.random.rand(), torch.rand(1))
        restore_rng(rng)
        reference = (random.random(), np.random.rand(), torch.rand(1))
        self.assertEqual(after[0:2], reference[0:2])
        torch.testing.assert_close(after[2], reference[2])
        second = estimate_importance(model, loader, {"loss": Loss()}, optimizer, state, gamma=0.5)
        torch.testing.assert_close(second["fisher"]["weight"], expected * 1.5)
        self.assertEqual(second["tasks"], 2)

    def test_recovery_reproduces_next_adamw_step_with_ewc_and_scheduler(self):
        model = Toy()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
        state = {"fisher": {"weight": torch.ones_like(model.weight)},
                 "anchor": {"weight": torch.zeros_like(model.weight)}}
        def step(m, opt, sched):
            opt.zero_grad()
            m(torch.rand(2)).square().backward()
            add_ewc_gradients(m, opt, state, 1)
            opt.step()
            sched.step()
        step(model, optimizer, scheduler)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "resume.pt")
            atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "rng": capture_rng(), "ewc": state}, path)
            step(model, optimizer, scheduler)
            ckpt = torch.load(path, map_location="cpu")
            resumed = Toy()
            opt = torch.optim.AdamW(resumed.parameters(), lr=0.01)
            sched = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.5)
            resumed.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            sched.load_state_dict(ckpt["scheduler"])
            restore_rng(ckpt["rng"])
            step(resumed, opt, sched)
            for a, b in zip(model.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertEqual(optimizer.param_groups[0]["lr"], opt.param_groups[0]["lr"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
