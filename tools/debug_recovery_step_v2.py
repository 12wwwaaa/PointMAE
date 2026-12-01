"""Temporary diagnostic wrapper; captures actual gradients without changing train sources."""
import os
import types
import torch
import train_val_ewc_v2 as driver
from ewc_utils_v2 import tree_to, capture_rng

prefix = os.environ['TRACE_PREFIX']
original_optimizer = driver.get_optimizer
original_adv = driver.get_adversarial_kl_loss
trace = {}
counter = [0]


def adversarial(model, batch, outputs, config):
    trace['filename'] = batch['filename']
    trace['data_loss_inputs'] = tree_to({k: outputs[k] for k in ['feature_align', 'feature_rec', 'center']}, 'cpu')
    return original_adv(model, batch, outputs, config)


def optimizer(*args, **kwargs):
    opt = original_optimizer(*args, **kwargs)
    step = opt.step

    def traced_step(self, *args, **kwargs):
        params = [p for group in opt.param_groups for p in group['params']]
        snapshot = {'parameters': tree_to(params, 'cpu'),
                    'gradients': tree_to([p.grad for p in params], 'cpu'),
                    'optimizer': tree_to(opt.state_dict(), 'cpu'),
                    'rng': capture_rng(), 'trace': trace.copy()}
        result = step(*args, **kwargs)
        snapshot['after'] = tree_to(params, 'cpu')
        torch.save(snapshot, prefix + '-%d.pt' % counter[0])
        counter[0] += 1
        return result

    opt.step = types.MethodType(traced_step, opt)
    return opt


driver.get_optimizer = optimizer
driver.get_adversarial_kl_loss = adversarial
driver.main()
