"""Check native/explicit KAA values, current-write gradients, and state solves."""
import json
import copy
import torch
from models.reconstructions.uniad import ContinuaLineArttention
from state_cl_utils import StateControl, protected_state


def main():
    torch.manual_seed(17)
    original = ContinuaLineArttention(8, 2, dropout=0).double()
    original.S = torch.randn(1, 8, 4, dtype=torch.float64)
    original.projection_matrix_q = torch.randn(4, 16, dtype=torch.float64)
    original.projection_matrix_k = torch.randn(4, 16, dtype=torch.float64)
    patched = copy.deepcopy(original)
    control = StateControl(patched)
    inputs = [torch.randn(13, 1, 8, dtype=torch.float64) for _ in range(3)]
    original.train(); patched.train()
    y0 = original(*inputs)
    with control.use('write'):
        y1 = patched(*inputs)
    torch.testing.assert_close(y0, y1, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(original.S, patched.S, rtol=1e-10, atol=1e-10)
    y0.square().mean().backward(); y1.square().mean().backward()
    for (name0,p0),(name1,p1) in zip(original.named_parameters(),patched.named_parameters()):
        assert name0 == name1
        torch.testing.assert_close(p0.grad,p1.grad,rtol=1e-9,atol=1e-10)
    before = patched.S.clone()
    patched.eval(); original.eval()
    with control.use('read'):
        y1 = patched(*inputs)
        y2 = patched(*inputs)
    torch.testing.assert_close(y1, original(*inputs))
    assert torch.equal(y1,y2) and torch.equal(before,patched.S)
    with control.use('virtual_write'):
        y = patched(*inputs)
    grads = torch.autograd.grad(y.square().mean(), patched.Wk.weight)[0]
    assert torch.isfinite(grads).all() and grads.abs().sum() > 0
    assert torch.equal(before,patched.S)
    control.clear()
    q = torch.randn(1,19,4,dtype=torch.float64)
    target = torch.randn(1,19,8,dtype=torch.float64)
    c = q.transpose(1,2)@q/19
    b = target.transpose(1,2)@q/19
    raw = before.clone().requires_grad_()
    solution = protected_state(raw,c,b,2.0)
    residual = solution-raw+2*(solution@c-b)
    assert residual.abs().max() < 1e-10
    solution.square().mean().backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert torch.equal(protected_state(raw,c,b,0),raw)
    print(json.dumps({'passed':True,'scope':'CPU KAA layer values/gradients/read/virtual-write/solve',
                      'max_solution_residual':residual.abs().max().item(),
                      'write_Wk_gradient_norm':grads.norm().item()}))


if __name__ == '__main__':
    main()
