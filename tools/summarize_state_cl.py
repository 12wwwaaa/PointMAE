"""Read-only progress and paired Task-2 diagnostic metric summary."""
import argparse
import json
from pathlib import Path

BRANCHES=('original','ewc','freeze_s','write_only','small_beta','response','write_ewc')
GROUPS={'old':['fish','seahorse','toffees'], 'new':['car','chicken','gemstone']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    print('branch\tsteps\tevaluated_files\told_output_mse\told_obj_auc\tnew_obj_auc\tall_obj_auc\tall_point_auc')
    for branch in BRANCHES:
        directory=args.output/branch
        step=0
        log=directory/'train.jsonl'
        if log.exists():
            for line in log.open():
                try:step=max(step,json.loads(line).get('step',0))
                except ValueError:continue
        drift='pending'
        diag=directory/'diagnostic.json'
        if diag.exists():drift='%.7g'%json.loads(diag.read_text())['old_normal_output_mse']
        metrics=directory/'metrics.json'
        values=['pending']*4
        if metrics.exists():
            m=json.loads(metrics.read_text())['metrics']
            group_means=[]
            for names in GROUPS.values():
                scores=[m[name+'_obj-AUROC_auc'] for name in names]
                group_means.append(sum(scores)/len(scores))
            values=['%.6f'%v for v in group_means+[m['mean_obj-AUROC_auc'],m['mean_pixel-AUROC_auc']]]
        dump_dir=directory/'eval_dumps'
        count=str(sum(1 for _ in dump_dir.glob('*.npz'))) if dump_dir.exists() else '-'
        if metrics.exists():count='complete'
        print('\t'.join([branch,str(step),count,drift]+values))
    for filename in ('verification.json','protocol.json'):
        path=args.output/filename
        print(filename+': '+('available' if path.exists() else 'pending'))
    print('Short mechanism study only; test feedback must not be used for repeated tuning.')


if __name__=='__main__':main()
