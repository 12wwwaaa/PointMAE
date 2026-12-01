#!/usr/bin/env bash
# Same four-stage sequence, one GPU; the only scientific treatment is lambda.
set -euo pipefail
cd "$(dirname "$0")"
exec 8>.pair_v2.lock
flock -n 8 || { echo "A paired experiment is already running" >&2; exit 1; }
grep -q '^RECOVERY_VERIFICATION_PASSED_WITH_TOLERANCE$' verification-recovery-final2.log
grep -q 'Task 4 complete' smoke-task3-4.log
PYTHON=/data/lxw/ENTER/envs/CL3AD/bin/python
export PYTHONPATH="../..${PYTHONPATH:+:$PYTHONPATH}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=1
"$PYTHON" -m unittest tools.test_ewc_utils_v2 -v > preflight-v2.log 2>&1
"$PYTHON" ../../tools/test_train_flow_v2.py >> preflight-v2.log 2>&1
"$PYTHON" ../../tools/record_protocol_v2.py
mkdir -p frozen_sources_v2
cp ../../tools/train_val_ewc_v2.py ../../tools/ewc_utils_v2.py config.yaml config_control.yaml frozen_sources_v2/
run_arm() {
    local config="$1" checkpoint="$2" logfile="$3"
    local args=(0 --config "$config")
    if [[ -s "$checkpoint" ]]; then args+=(--resume auto); fi
    date -Is
    echo "START $config GPU=0 log=$logfile"
    bash train_torch.sh "${args[@]}" >> "$logfile" 2>&1
    "$PYTHON" -c 'import sys,torch; c=torch.load(sys.argv[1],map_location="cpu"); assert c["task_id"]==4 and c["phase"]=="boundary" and c["epoch"]==500; print("ARM_COMPLETE",sys.argv[1])' "$checkpoint"
    "$PYTHON" ../../tools/summarize_continual_v2.py "$(dirname "$checkpoint")"
}
run_arm config_control.yaml checkpoints_ewc_v2_3_3_3_3_control/latest_v2.pth.tar formal-control-gpu0.log
run_arm config.yaml checkpoints_ewc_v2_3_3_3_3/latest_v2.pth.tar formal-ewc-gpu0.log
date -Is
echo PAIRED_EXPERIMENT_COMPLETE
