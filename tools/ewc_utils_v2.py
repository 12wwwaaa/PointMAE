"""Single-GPU online EWC using an explicitly labelled reconstruction-gradient proxy.

For the current batch_size=1 experiment this averages per-sample squared
reconstruction-loss gradients. It is not an exact likelihood Fisher estimator.
"""
import os
import random
import numpy as np
import torch


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def load_model_state(model, state):
    """Materialize registered lazy buffers before strict loading (KAA S/projections)."""
    device = next(model.parameters()).device
    for path, module in model.named_modules():
        prefix = path + "." if path else ""
        for name, value in module._buffers.items():
            key = prefix + name
            if value is None and key in state and name not in module._non_persistent_buffers_set:
                module._buffers[name] = torch.empty_like(state[key], device=device)
    return model.load_state_dict(state, strict=True)


def tree_to(value, device):
    if torch.is_tensor(value):
        return value.detach().to(device).clone()
    if isinstance(value, dict):
        return {k: tree_to(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [tree_to(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(tree_to(v, device) for v in value)
    return value


def capture_rng():
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None:
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def atomic_save(state, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp = path + ".tmp"
    try:
        torch.save(state, temp)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def estimate_importance(model, loader, criterion, optimizer, previous=None,
                        gamma=1.0, max_batches=None):
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("ewc_gamma must be within [0,1]")
    if getattr(loader, "batch_size", 1) != 1:
        raise ValueError("This estimator requires batch_size=1 for sample-gradient squares")
    raw = unwrap(model)
    ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    params = {n: p for n, p in raw.named_parameters() if id(p) in ids and p.requires_grad}
    if not params:
        raise ValueError("No trainable optimizer parameters for EWC")
    rng = capture_rng()
    modes = {m: m.training for m in raw.modules()}
    sums = {}
    batches = 0
    try:
        raw.eval()
        for batch in loader:
            outputs = raw(batch)  # Bypass DDP bookkeeping during importance estimation.
            loss = sum(c.weight * c(outputs) for c in criterion.values())
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite reconstruction loss during importance estimation")
            grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
            for (name, _), grad in zip(params.items(), grads):
                if grad is not None:
                    if not torch.isfinite(grad).all():
                        raise RuntimeError("Non-finite importance gradient: " + name)
                    if name not in sums:
                        sums[name] = torch.zeros_like(grad)
                    sums[name].add_(grad.detach().square())
            batches += 1
            if max_batches is not None and batches >= max_batches:
                break
        if not batches or not sums:
            raise RuntimeError("Importance estimation produced no usable gradients")
        for name, value in sums.items():
            value.div_(batches)
        if previous is not None:
            for name, old in previous["fisher"].items():
                if name not in params:
                    raise ValueError("EWC parameter set changed: " + name)
                if name not in sums:
                    sums[name] = torch.zeros_like(params[name])
                sums[name].add_(old.to(sums[name]), alpha=gamma)
        return {
            "fisher": sums,
            "anchor": {n: params[n].detach().clone() for n in sums},
            "tasks": 1 + (previous or {}).get("tasks", 0),
            "estimator": "per_sample_reconstruction_gradient_squared",
            "batches": batches, "gamma": gamma,
        }
    finally:
        for module, training in modes.items():
            module.training = training
        restore_rng(rng)


@torch.no_grad()
def add_ewc_gradients(model, optimizer, state, coefficient):
    if state is None or coefficient == 0:
        return {"penalty": 0.0, "grad_norm": 0.0, "task_grad_norm": 0.0}
    if coefficient < 0:
        raise ValueError("ewc_lambda must be non-negative")
    ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    device = next(unwrap(model).parameters()).device
    penalty = torch.zeros((), device=device)
    ewc_squared = torch.zeros_like(penalty)
    task_squared = torch.zeros_like(penalty)
    names = dict(unwrap(model).named_parameters())
    for name, importance in state["fisher"].items():
        param = names[name]
        if id(param) not in ids or not param.requires_grad:
            raise ValueError("EWC parameter is no longer optimized: " + name)
        diff = param.detach() - state["anchor"][name]
        gradient = 2.0 * coefficient * importance * diff
        penalty.add_(coefficient * (importance * diff.square()).sum())
        ewc_squared.add_(gradient.square().sum())
        if param.grad is None:
            # Regularization also acts when the current data loss does not use a parameter.
            param.grad = gradient.clone()
        else:
            task_squared.add_(param.grad.square().sum())
            param.grad.add_(gradient)
    if not torch.isfinite(penalty) or not torch.isfinite(ewc_squared):
        raise RuntimeError("Non-finite EWC regularization")
    return {"penalty": penalty.item(), "grad_norm": ewc_squared.sqrt().item(),
            "task_grad_norm": task_squared.sqrt().item()}
