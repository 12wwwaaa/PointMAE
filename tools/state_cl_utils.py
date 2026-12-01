"""Explicit KAA read/write controls for isolated single-GPU diagnostics."""
import contextlib
import types
import torch
from models.reconstructions.uniad import (
    ContinuaLineArttention, softmax_kernel_transformation,
)


def state_modules(model):
    return {n: m for n, m in model.named_modules()
            if isinstance(m, ContinuaLineArttention)}


def state_snapshot(model):
    return {n: m.S.detach().clone() for n, m in state_modules(model).items()}


def restore_states(model, states):
    for n, m in state_modules(model).items():
        m.S = states[n].detach().clone()


def state_drift(model, previous):
    return {n: float((m.S.detach()-previous[n]).norm().item() /
                     max(previous[n].norm().item(), 1e-12))
            for n, m in state_modules(model).items()}


def protected_state(candidate, gram, cross, strength):
    if strength == 0:
        return candidate
    eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    system = eye + strength * gram
    rhs = candidate + strength * cross
    return torch.linalg.solve(system, rhs.transpose(-1, -2)).transpose(-1, -2)


class StateControl:
    """Patch instances only; the repository class and state_dict are unchanged."""
    def __init__(self, model):
        self.modules = state_modules(model)
        self.mode = 'write'
        self.capture = None
        self.pending = {}
        self.statistics = {}
        self.strength = 0.0
        for name, module in self.modules.items():
            if module.S is None or module.projection_matrix_q is None or module.projection_matrix_k is None:
                raise ValueError('Expected initialized checkpoint buffers: ' + name)
            module._state_cl_original_forward = module.forward
            module._state_cl_name = name
            module._state_cl_control = self
            module.forward = types.MethodType(explicit_forward, module)

    @contextlib.contextmanager
    def use(self, mode, capture=None):
        before = self.mode, self.capture
        self.mode, self.capture = mode, capture
        try:
            yield self
        finally:
            self.mode, self.capture = before

    def clear(self):
        self.pending = {}

    def constrain(self, name, candidate):
        if self.strength and name in self.statistics:
            gram, cross = self.statistics[name]
            return protected_state(candidate, gram, cross, self.strength)
        return candidate

    @torch.no_grad()
    def constrain_buffers(self):
        for name, module in self.modules.items():
            module.S = self.constrain(name, module.S).detach()


def explicit_forward(module, query, key, value, **kwargs):
    ctl = module._state_cl_control
    if ctl.mode == 'native':
        return module._state_cl_original_forward(query, key, value, **kwargs)
    name = module._state_cl_name
    q = module.Wq(query)
    k = module.Wk(key)
    q = softmax_kernel_transformation(q, True, module.projection_matrix_q).permute(1, 0, 2)
    k = softmax_kernel_transformation(k, False, module.projection_matrix_k).permute(1, 0, 2)
    v = value.permute(1, 0, 2)
    state = module.S
    if ctl.mode == 'virtual_read':
        state = ctl.pending.get(name, state)
    if ctl.mode in ('write', 'virtual_write'):
        old = torch.einsum('bnm,bmd->bnd', k, state.permute(0, 2, 1))
        new = (1-module.beta)*old + module.beta*(1+module.alpha)*v
        candidate = state - torch.einsum('bnd,bnm->bdm', old, k)
        candidate = candidate + torch.einsum('bnd,bnm->bdm', new, k)
        state = ctl.constrain(name, candidate)
        if ctl.mode == 'virtual_write':
            ctl.pending[name] = state
        else:
            module.S = state.detach()
    output = torch.einsum('bdm,bnm->bnd', state, q)
    if ctl.capture is not None:
        count = min(64, q.shape[1])
        idx = torch.linspace(0, q.shape[1]-1, count, device=q.device).long()
        ctl.capture[name] = (q[:, idx].detach().clone(), output[:, idx].detach().clone())
    return output.permute(1, 0, 2)


@torch.no_grad()
def response_statistics(reconstruction, control, memory, teacher_responses, device):
    accum = {}
    before = {m: m.training for m in reconstruction.modules()}
    try:
        reconstruction.eval()
        for record, targets in zip(memory, teacher_responses):
            capture = {}
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in record.items()}
            with control.use('read', capture):
                reconstruction(inputs)
            for name, (q, _) in capture.items():
                y = targets[name].to(device)
                gram = q.transpose(1, 2) @ q
                cross = y.transpose(1, 2) @ q
                if name not in accum:
                    accum[name] = [gram, cross, q.shape[1]]
                else:
                    accum[name][0].add_(gram)
                    accum[name][1].add_(cross)
                    accum[name][2] += q.shape[1]
        return {name: (g/n, b/n) for name, (g, b, n) in accum.items()}
    finally:
        for module, training in before.items():
            module.training = training


def importance(reconstruction, control, records, kind, device):
    params = {n: p for n, p in reconstruction.named_parameters()
              if p.requires_grad and not n.startswith('cls_head_finetune')}
    sums = {}
    modes = {m: m.training for m in reconstruction.modules()}
    control.clear()
    try:
        reconstruction.eval()
        for index, record in enumerate(records):
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in record.items()}
            control.clear()
            if kind == 'static':
                with control.use('read'):
                    outputs = reconstruction(inputs)
            elif kind == 'write_same':
                with control.use('virtual_write'):
                    outputs = reconstruction(inputs)
            elif kind == 'write_pair':
                with control.use('virtual_write'):
                    reconstruction(inputs)
                other = records[(index+1) % len(records)]
                other = {k: v.to(device) if torch.is_tensor(v) else v for k, v in other.items()}
                with control.use('virtual_read'):
                    outputs = reconstruction(other)
            else:
                raise ValueError(kind)
            # NLL with fixed sigma=1; divide score by D/2 to retain legacy MSE scale.
            # This is a declared scalar-rescaled empirical Fisher, not exact model Fisher.
            residual = outputs['feature_rec'] - outputs['feature_align']
            nll = .5 * residual.square().sum()
            scalar = nll / (.5 * residual.numel())
            grads = torch.autograd.grad(scalar, tuple(params.values()), allow_unused=True)
            for (name, param), grad in zip(params.items(), grads):
                if grad is not None:
                    if not torch.isfinite(grad).all():
                        raise RuntimeError('Nonfinite importance: ' + name)
                    if name not in sums:
                        sums[name] = torch.zeros_like(param)
                    sums[name].add_(grad.detach().square())
            del grads, outputs, scalar, nll, residual
            control.clear()
        for tensor in sums.values():
            tensor.div_(len(records))
        return {'fisher': {'reconstruction.'+n: v for n, v in sums.items()},
                'anchor': {'reconstruction.'+n: params[n].detach().clone() for n in sums},
                'estimator': 'gaussian_empirical_fisher_rescaled_mse_' + kind,
                'observations': len(records), 'sigma': 1.0,
                'score_scale': 'NLL/(D/2); variable-D inputs need separate treatment'}
    finally:
        control.clear()
        for module, training in modes.items():
            module.training = training


def importance_summary(state):
    result = {}
    for name, value in state['fisher'].items():
        result[name] = {'numel': value.numel(), 'nonzero': int(torch.count_nonzero(value)),
                        'max': value.max().item(), 'sum': value.sum().item()}
    return result
