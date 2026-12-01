#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/data/lxw/C3DAD${PYTHONPATH:+:$PYTHONPATH}
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
PY=/data/lxw/ENTER/envs/CL3AD/bin/python
ROOT=/data/lxw/C3DAD
OUT=$ROOT/experiments/state_cl_diagnostic/run_20261117_b
mkdir -p "$OUT"
exec 9>"$OUT/runner.lock"
flock -n 9 || exit 2
cd "$ROOT/experiments/real3d_ewc_v2"
COMMON=(--config "$PWD/config.yaml" --parent "$PWD/checkpoints_ewc_v2_3_3_3_3/task_1_last.pth.tar" --output "$OUT" --steps 100)
trap 'printf "Runner failed at line %s\n" "$LINENO"; exit 1' ERR
"$PY" "$ROOT/tools/test_state_cl.py" > "$OUT/layer-verification.log" 2>&1
"$PY" "$ROOT/tools/train_val_state_cl.py" prepare "${COMMON[@]}" > "$OUT/prepare.log" 2>&1
"$PY" "$ROOT/tools/train_val_state_cl.py" verify "${COMMON[@]}" > "$OUT/verify.log" 2>&1
for branch in original ewc freeze_s write_only small_beta response write_ewc; do
    printf 'Training branch %s at %s\n' "$branch" "$(date --iso-8601=seconds)"
    "$PY" "$ROOT/tools/train_val_state_cl.py" train "${COMMON[@]}" --branch "$branch" > "$OUT/train-$branch.log" 2>&1
done
for branch in original ewc freeze_s write_only small_beta response write_ewc; do
    printf 'Evaluating branch %s at %s\n' "$branch" "$(date --iso-8601=seconds)"
    "$PY" "$ROOT/tools/train_val_state_cl.py" evaluate "${COMMON[@]}" --branch "$branch" > "$OUT/eval-$branch.log" 2>&1
done
printf 'All diagnostic branches completed at %s\n' "$(date --iso-8601=seconds)"
