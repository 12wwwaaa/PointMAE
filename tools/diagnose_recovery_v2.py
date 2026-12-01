import sys
from pathlib import Path
import torch
folder = Path(sys.argv[1])
a = torch.load(folder / 'reference_task1_boundary.pth.tar', map_location='cpu')
b = torch.load(folder / 'latest_v2.pth.tar', map_location='cpu')
for section in ['state_dict', 'ewc_state']:
    x, y = a[section], b[section]
    if section == 'ewc_state':
        x, y = x['fisher'], y['fisher']
    values = []
    for key in x:
        if torch.is_tensor(x[key]) and x[key].numel():
            diff = (x[key].double()-y[key].double()).abs()
            values.append((diff.max().item(), key, x[key].abs().max().item()))
    print(section, sorted(values, reverse=True)[:8])
print('rng_cpu_equal', torch.equal(a['rng_state']['torch'], b['rng_state']['torch']))
print('rng_cuda_equal', [torch.equal(x,y) for x,y in zip(a['rng_state']['cuda'],b['rng_state']['cuda'])])
print('numpy_equal', (a['rng_state']['numpy'][1] == b['rng_state']['numpy'][1]).all())
print('python_equal', a['rng_state']['python'] == b['rng_state']['python'])
print('best_metric',a['best_metric'],b['best_metric'])
