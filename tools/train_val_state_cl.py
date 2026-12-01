"""Isolated Task-1 -> Task-2 mechanism study, not a full benchmark replacement."""
import argparse
import copy
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
import torch.distributed as dist
import yaml
from easydict import EasyDict
from torch import nn
from torch.utils.data import DataLoader
from models.model_helper import ModelHelper
from datasets.data_builder import build_dataloader
from utils.ConstrainedSGD import ConstrainedSGD
from ewc_utils_v2 import (load_model_state, capture_rng, restore_rng, tree_to,
                          atomic_save, add_ewc_gradients)
from state_cl_utils import (StateControl, state_snapshot, restore_states, state_drift,
                            importance, importance_summary, response_statistics)
import train_val_ewc_v2 as reference


BRANCHES = ('original', 'ewc', 'freeze_s', 'write_only', 'small_beta', 'response', 'write_ewc')


class SingleGPU(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, inputs):
        return self.module(inputs)


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def log_event(path, **values):
    values['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(path, 'a') as stream:
        stream.write(json.dumps(values, allow_nan=False, default=float)+'\n')
    print(json.dumps(values, allow_nan=False, default=float), flush=True)


def to_gpu(record):
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in record.items()}


def record_bytes(record):
    return sum(v.numel()*v.element_size() for v in record.values() if torch.is_tensor(v))


def same_tensors(before, after):
    return before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)


def rng_equal(a, b):
    return (a['python'] == b['python'] and np.array_equal(a['numpy'][1], b['numpy'][1])
            and a['numpy'][0] == b['numpy'][0] and a['numpy'][2:] == b['numpy'][2:]
            and torch.equal(a['torch'],b['torch'])
            and all(torch.equal(x,y) for x,y in zip(a['cuda'],b['cuda'])))


def create_model(cfg, checkpoint):
    model = SingleGPU(ModelHelper(copy.deepcopy(cfg.net)).cuda())
    load_model_state(model, checkpoint['state_dict'])
    for name in cfg.frozen_layers:
        for param in getattr(model.module,name).parameters():
            param.requires_grad_(False)
    for param in model.module.reconstruction.cls_head_finetune.parameters():
        param.requires_grad_(False)
    return model


@torch.no_grad()
def cache_features(model, dataset):
    model.eval()
    records = []
    # Fixed dataset order and workers=0 isolate sampling from training RNG.
    for batch in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
        inputs = to_gpu(batch)
        features = model.module.backbone(inputs)
        records.append({'xyz_features': features['xyz_features'].detach().cpu(),
                        'center': features['center'].detach().cpu(),
                        'filename': batch['filename'], 'clsname': batch['clsname']})
    return records


def prepare(args, cfg, parent, output):
    prepared = output/'prepared.pth.tar'
    if prepared.exists():
        raise FileExistsError('Prepared data exists; keep immutable: '+str(prepared))
    model = create_model(cfg,parent)
    control = StateControl(model.module)
    restore_rng(parent['rng_state'])
    frozen_rng = capture_rng()
    train, val = build_dataloader(copy.deepcopy(cfg.dataset),distributed=False)
    old = cache_features(model,train[0].dataset)
    current = cache_features(model,train[1].dataset)
    selected = []
    # Seeded per-class single-cloud selection is an explicit diagnostic budget.
    chooser = np.random.RandomState(args.seed)
    for category in sorted(set(r['clsname'][0] for r in old)):
        choices = [r for r in old if r['clsname'][0] == category]
        selected.append(choices[int(chooser.randint(len(choices)))])
    memory_bytes = sum(record_bytes(r) for r in selected)
    if memory_bytes > args.memory_mib*1024**2:
        raise ValueError('Three complete normal feature records need %d bytes; declared budget is %d'
                         % (memory_bytes,args.memory_mib*1024**2))
    responses, outputs = [], []
    model.eval()
    with torch.no_grad():
        for record in selected:
            capture = {}
            with control.use('read', capture):
                result = model.module.reconstruction(to_gpu(record))
            responses.append({n:y.cpu() for n,(_,y) in capture.items()})
            features=result['feature_rec']
            indices=torch.linspace(0,features.shape[-1]-1,min(64,features.shape[-1]),device=features.device).long()
            outputs.append(features[...,indices].cpu())
    target_bytes = sum(t.numel()*t.element_size() for t in outputs)
    target_bytes += sum(t.numel()*t.element_size() for r in responses for t in r.values())
    if memory_bytes+target_bytes > args.memory_mib*1024**2:
            raise ValueError('Records+response targets need %d bytes; budget %d' %
                             (memory_bytes+target_bytes,args.memory_mib*1024**2))
    states = state_snapshot(model.module)
    weights = {n:p.detach().clone() for n,p in model.named_parameters()}
    estimates = {}
    summaries = {}
    for kind in ('static','write_same','write_pair'):
        restore_rng(frozen_rng)
        before = capture_rng()
        started = time.time()
        estimate = importance(model.module.reconstruction,control,old,kind,'cuda')
        assert same_tensors(states,state_snapshot(model.module))
        assert same_tensors(weights,dict(model.named_parameters()))
        assert rng_equal(before,capture_rng()), 'Importance consumed RNG: '+kind
        summaries[kind] = importance_summary(estimate)
        estimates[kind] = tree_to(estimate,'cpu')
        log_event(output/'events.jsonl',phase='importance',kind=kind,seconds=time.time()-started,
                  protected_tensors=len(estimate['fisher']),
                  wk_tensors=sum('.Wk.' in n for n in estimate['fisher']))
        del estimate
    restore_rng(frozen_rng)
    generator = np.random.RandomState(args.seed)
    order = []
    while len(order) < args.steps:
        order.extend(generator.permutation(len(current)).tolist())
    payload = {'format':'state-cl-prepared-1','parent_sha256':sha(args.parent),
               'source_hashes':args.source_hashes,
               'config_sha256':sha(args.config), 'memory':selected,'teacher_responses':responses,
               'teacher_outputs':outputs,'current':current,'importance':estimates,
               'rng':capture_rng(),'order':order[:args.steps],
               'metadata':{'memory_records':len(selected),'memory_bytes':memory_bytes,
                           'target_bytes':target_bytes,'budget_bytes':args.memory_mib*1024**2,
                           'old_estimation_samples':len(old),'current_samples':len(current),
                           'feature_shapes':[list(r['xyz_features'].shape) for r in selected],
                           'teacher_output_positions':'64 evenly spaced tokens per complete cloud',
                           'seed':args.seed,'steps':args.steps,
                           'reference':'Task1 last teacher; RPP computation omitted in ALL diagnostic branches; '
                                       'cached frozen features; not original v2 exact continuation',
                           'old_data_access':'Task1 training read once for diagnostic fork; not replay-free',
                           'importance_scale':'Gaussian NLL score divided by D/2 = mean MSE score'}}
    atomic_save(payload,str(prepared))
    (output/'importance_summary.json').write_text(json.dumps(summaries,indent=2))
    (output/'protocol.json').write_text(json.dumps(payload['metadata'],indent=2))
    log_event(output/'events.jsonl',phase='prepared',**payload['metadata'])


def load_prepared(args):
    prepared = torch.load(str(Path(args.output)/'prepared.pth.tar'),map_location='cpu')
    if prepared['parent_sha256'] != sha(args.parent):
        raise ValueError('Parent checkpoint changed')
    if prepared['source_hashes'] != args.source_hashes or prepared['config_sha256'] != sha(args.config):
        raise ValueError('Sources/config changed; use a new output directory')
    if prepared['metadata']['steps'] != args.steps:
        raise ValueError('Step budget differs from prepared protocol')
    return prepared


def verify(args,cfg,parent,output):
    prepared=load_prepared(args)
    model=create_model(cfg,parent)
    ctl=StateControl(model.module)
    reconstruction=model.module.reconstruction
    inputs=to_gpu(prepared['current'][0])
    initial=state_snapshot(model.module)
    model.train()
    restore_rng(prepared['rng'])
    rng=capture_rng()
    with ctl.use('native'):
        native=reconstruction(inputs)['feature_rec']
    native_loss=native.square().mean()
    native_loss.backward()
    native_grads={n:p.grad.detach().clone() for n,p in reconstruction.named_parameters() if p.grad is not None}
    native_states=state_snapshot(model.module)
    model.zero_grad(set_to_none=True)
    restore_states(model.module,initial);restore_rng(rng)
    with ctl.use('write'):
        explicit=reconstruction(inputs)['feature_rec']
    explicit.square().mean().backward()
    torch.testing.assert_close(native,explicit,rtol=3e-5,atol=3e-6)
    for n,m in ctl.modules.items():
        torch.testing.assert_close(m.S,native_states[n],rtol=3e-5,atol=3e-6)
    grad_errors={}
    for n,p in reconstruction.named_parameters():
        if n in native_grads:
            torch.testing.assert_close(p.grad,native_grads[n],rtol=1e-4,atol=3e-6)
            if '.Wk.' in n or '.Wq.' in n:
                grad_errors[n]=float((p.grad-native_grads[n]).abs().max())
    model.zero_grad(set_to_none=True)
    restore_states(model.module,initial)
    model.eval();restore_rng(rng)
    with torch.no_grad(),ctl.use('read'):
        a=reconstruction(inputs)['feature_rec']
        b=reconstruction(inputs)['feature_rec']
    assert torch.equal(a,b)
    assert same_tensors(initial,state_snapshot(model.module))
    assert rng_equal(rng,capture_rng())
    # Verify deterministic next optimization step after a full save/load.
    optimizer=ConstrainedSGD(reconstruction.base_named_parameters(),lr=1)
    before=tree_to(model.state_dict(),'cpu')
    base_rng=capture_rng()
    def step_once():
        model.train();optimizer.zero_grad(set_to_none=True)
        with ctl.use('write'):
            result=reconstruction(inputs)
        loss=(result['feature_rec']-result['feature_align']).square().mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(reconstruction.parameters(),.1);optimizer.step()
    step_once()
    expected=tree_to(model.state_dict(),'cpu')
    load_model_state(model,before);restore_rng(base_rng)
    optimizer=ConstrainedSGD(reconstruction.base_named_parameters(),lr=1)
    step_once()
    actual=tree_to(model.state_dict(),'cpu')
    for key in expected:
        torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)
    result={'passed':True,'checks':['real-model-native-write-values-and-gradients',
             'read-only-buffer-and-RNG-invariance','next-step-replay-exact'],
             'output_max_error':float((native-explicit).abs().max()),'write_grad_errors':grad_errors}
    (output/'verification.json').write_text(json.dumps(result,indent=2))
    log_event(output/'events.jsonl',phase='verification',passed=True)


def train(args,cfg,parent,output):
    prepared=load_prepared(args)
    if not (output/'verification.json').exists():
        raise RuntimeError('Run verification before branch training')
    branch_dir=output/args.branch
    branch_dir.mkdir(exist_ok=True)
    lock=open(branch_dir/'.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    final=branch_dir/'last.pth.tar'
    if final.exists():
        raise FileExistsError('Completed branch exists; will not overwrite: '+str(final))
    latest=branch_dir/'latest.pth.tar'
    model=create_model(cfg,parent)
    teacher=create_model(cfg,parent)
    model_control=StateControl(model.module)
    reconstruction=model.module.reconstruction
    teacher.eval()
    optimizer=ConstrainedSGD(reconstruction.base_named_parameters(),lr=1)
    estimate=tree_to(prepared['importance']['write_pair' if args.branch=='write_ewc' else 'static'],'cuda')
    coefficient=args.ewc_lambda if args.branch in ('ewc','response','write_ewc') else 0
    start=0
    restore_rng(prepared['rng'])
    signature={'source_hashes':args.source_hashes,'parent_sha256':prepared['parent_sha256'],
               'branch':args.branch,'steps':args.steps,'ewc_lambda':args.ewc_lambda,
               'response_strength':args.response_strength,'small_beta_factor':args.small_beta_factor,
               'prepared_sha256':sha(output/'prepared.pth.tar')}
    if latest.exists():
        recovery=torch.load(str(latest),map_location='cpu')
        if recovery['signature'] != signature:
            raise ValueError('Branch signature differs')
        load_model_state(model,recovery['state_dict'])
        optimizer.load_state_dict(recovery['optimizer'])
        start=recovery['step'];restore_rng(recovery['rng'])
    if args.branch=='small_beta':
        for module in model_control.modules.values():
            module.beta*=args.small_beta_factor
    teacher_parameters={n:p.detach().clone() for n,p in reconstruction.named_parameters()}
    def save(step,path):
        atomic_save({'format':'state-cl-branch-1','signature':signature,'step':step,
                     'state_dict':tree_to(model.state_dict(),'cpu'),
                     'optimizer':tree_to(optimizer.state_dict(),'cpu'),'rng':capture_rng(),
                     'parent':str(args.parent),'task_id':2,'phase':'diagnostic_training',
                     'ewc':tree_to(estimate,'cpu') if coefficient else None},str(path))
    for step in range(start,args.steps):
        started=time.time()
        model.train();teacher.eval()
        before=state_snapshot(model.module)
        # Every branch reads the same historical records the same number of times.
        common_statistics=response_statistics(reconstruction,model_control,prepared['memory'],
                                              prepared['teacher_responses'],'cuda')
        if args.branch=='response':
            model_control.statistics=common_statistics
            traces=[float(g.diagonal(dim1=-2,dim2=-1).sum()/g.shape[-1])
                    for g,b in model_control.statistics.values()]
            # Dimensionless soft protection: lambda_l * mean_eigenvalue(C_l)=strength.
            model_control.statistics={n:(g/max(float(g.diagonal(dim1=-2,dim2=-1).mean()),1e-12),
                                            b/max(float(g.diagonal(dim1=-2,dim2=-1).mean()),1e-12))
                                      for n,(g,b) in model_control.statistics.items()}
            model_control.strength=args.response_strength
        reference.update_ema_variables(model,teacher,.1,step,['reconstruction'])
        interpolation_drift=state_drift(model.module,before)
        if args.branch=='freeze_s':
            restore_states(model.module,before)
        if args.branch=='write_only':
            with torch.no_grad():
                for n,p in reconstruction.named_parameters():
                    p.copy_(teacher_parameters[n])
        if args.branch=='response':
            model_control.constrain_buffers()
        pre_forward=state_snapshot(model.module)
        record=to_gpu(prepared['current'][prepared['order'][step]])
        optimizer.zero_grad(set_to_none=True)
        mode='read' if args.branch=='freeze_s' else 'write'
        if args.branch=='write_only':
            with torch.no_grad(),model_control.use(mode):
                result=reconstruction(record)
            loss=(result['feature_rec']-result['feature_align']).square().mean()
            stats={'penalty':0,'grad_norm':0,'task_grad_norm':0}
        else:
            with model_control.use(mode):
                result=reconstruction(record)
            loss=(result['feature_rec']-result['feature_align']).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite reconstruction loss')
            loss.backward()
            coverage={group:sum(p.grad is not None for n,p in reconstruction.named_parameters() if group in n)
                      for group in ('Wk','Wq')}
            stats=add_ewc_gradients(model,optimizer,estimate,coefficient)
            torch.nn.utils.clip_grad_norm_(reconstruction.parameters(),cfg.trainer.clip_max_norm)
            optimizer.step()
        if args.branch=='freeze_s':
            assert same_tensors(before,state_snapshot(model.module))
        if args.branch=='write_only':
            assert same_tensors(teacher_parameters,dict(reconstruction.named_parameters()))
        drift=state_drift(model.module,pre_forward)
        log_event(branch_dir/'train.jsonl',phase='train',branch=args.branch,step=step+1,
                  sample=record['filename'][0],loss=float(loss),seconds=time.time()-started,
                  interpolation_state_drift=interpolation_drift,forward_state_drift=drift,
                  gradients=coverage if args.branch!='write_only' else {},ewc=stats)
        if (step+1)%10==0 or step+1==args.steps:
            save(step+1,latest)
    # Common read-only old-normal output drift; isolates RNG from training state.
    checkpoint_rng=capture_rng();model.eval();drifts=[]
    with torch.no_grad(),model_control.use('read'):
        for record,target in zip(prepared['memory'],prepared['teacher_outputs']):
            result=reconstruction(to_gpu(record))['feature_rec']
            indices=torch.linspace(0,result.shape[-1]-1,min(64,result.shape[-1]),device=result.device).long()
            result=result[...,indices]
            drifts.append(float((result-target.cuda()).square().mean()))
    restore_rng(checkpoint_rng)
    save(args.steps,final)
    summary={'branch':args.branch,'steps':args.steps,'old_normal_output_mse':float(np.mean(drifts)),
             'claim':'mechanism diagnostic only; no benchmark conclusion from 100 steps'}
    (branch_dir/'diagnostic.json').write_text(json.dumps(summary,indent=2))
    log_event(output/'events.jsonl',phase='branch_complete',**summary)
    lock.close()


def evaluate(args,cfg,parent,output):
    prepared=load_prepared(args)
    branch_dir=output/args.branch
    checkpoint=torch.load(str(branch_dir/'last.pth.tar'),map_location='cpu')
    if checkpoint['signature']['source_hashes'] != args.source_hashes:
        raise ValueError('Evaluation source mismatch')
    if (branch_dir/'metrics.json').exists():
        raise FileExistsError('Metrics already exist')
    model=create_model(cfg,parent)
    load_model_state(model,checkpoint['state_dict'])
    ctl=StateControl(model.module)
    restore_rng(prepared['rng'])
    before=state_snapshot(model.module)
    train_loaders,val_loaders=build_dataloader(copy.deepcopy(cfg.dataset),distributed=False)
    # Reuse original complete evaluator, including its point interpolation and pooling.
    cfg.evaluator.eval_dir=str(branch_dir/'eval_dumps')
    if Path(cfg.evaluator.eval_dir).exists():
        raise FileExistsError('Prior evaluation dumps exist; audit partial evaluation first')
    reference.config=cfg;reference.args=SimpleNamespace(evaluate=False)
    model.eval()
    with ctl.use('read'):
        metrics,_=reference.validate(train_loaders[1],val_loaders[1],model,1,ori_feature={})
    assert same_tensors(before,state_snapshot(model.module))
    result={'branch':args.branch,'task':2,'steps':args.steps,'all_seen_classes':True,
            'metrics':metrics,'checkpoint_sha256':sha(branch_dir/'last.pth.tar'),
            'evaluation_rng':'common prepared RNG restored before loader construction',
            'warning':'Short diagnostic on public test set; do not use repeated test feedback to tune'}
    (branch_dir/'metrics.json').write_text(json.dumps(result,indent=2,default=float))
    log_event(output/'events.jsonl',phase='evaluation_complete',branch=args.branch)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','verify','train','evaluate'))
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--parent',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--branch',choices=BRANCHES,default='original')
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--memory-mib',type=int,default=64)
    p.add_argument('--ewc-lambda',type=float,default=1000.)
    p.add_argument('--response-strength',type=float,default=1.)
    p.add_argument('--small-beta-factor',type=float,default=.1)
    args=p.parse_args()
    for name in ('config','parent','output'):
        setattr(args,name,getattr(args,name).expanduser().resolve())
    args.output.mkdir(parents=True,exist_ok=True)
    os.chdir(str(args.config.parent))
    cfg=EasyDict(yaml.safe_load(args.config.read_text()))
    cfg.dataset.workers=0
    cfg.trainer.print_freq_step=50
    if cfg.dataset.batch_size!=1 or not cfg.AD_training or cfg.cls_training:
        raise ValueError('Requires AD-only batch_size=1')
    root=Path(__file__).resolve().parents[1]
    source_names=['tools/train_val_state_cl.py','tools/state_cl_utils.py','tools/train_val_ewc_v2.py',
                  'tools/ewc_utils_v2.py','models/reconstructions/uniad.py','models/model_helper.py',
                  'utils/ConstrainedSGD.py','datasets/custom_dataset.py','utils/eval_helper.py']
    args.source_hashes={name:sha(root/name) for name in source_names}
    task_suffix=''.join('_'+str(n) for n in cfg.dataset.task_num)
    for split in ('train','test'):
        base=cfg.dataset[split].meta_file
        for task in (1,2):
            path=(args.config.parent/(base+task_suffix+'_'+str(task)+'.json')).resolve()
            args.source_hashes['data:'+str(path)]=sha(path)
    # One direct process, no DDP hooks, one local process group for the shared evaluator.
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    parent=torch.load(str(args.parent),map_location='cpu')
    if parent.get('format_version')!=2 or parent.get('task_id')!=1 or parent.get('phase')!='boundary' or parent.get('smoke'):
        raise ValueError('Expected real v2 Task1 boundary checkpoint')
    pgfile=args.output/('.pg_'+str(os.getpid()))
    dist.init_process_group('nccl',init_method='file://'+str(pgfile),rank=0,world_size=1)
    try:
        {'prepare':prepare,'verify':verify,'train':train,'evaluate':evaluate}[args.phase](args,cfg,parent,args.output)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
