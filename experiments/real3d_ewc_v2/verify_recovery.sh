#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=/data/lxw/ENTER/envs/CL3AD/bin/python
OUT=checkpoints_ewc_v2_3_3_3_3_recovery/smoke
OPTS=(0 --config config_recovery.yaml --smoke --smoke-epochs 2)
bash train_torch.sh "${OPTS[@]}" --stop-after-epoch 1
cp "$OUT/latest_v2.pth.tar" "$OUT/replay_task1_epoch1.pth.tar"
bash train_torch.sh "${OPTS[@]}" --resume auto --stop-after-task 1
cp "$OUT/latest_v2.pth.tar" "$OUT/reference_task1_boundary.pth.tar"
bash train_torch.sh "${OPTS[@]}" --resume "$OUT/replay_task1_epoch1.pth.tar" --stop-after-task 1
"$PYTHON" ../../tools/check_ewc_recovery_v2.py "$OUT/reference_task1_boundary.pth.tar" "$OUT/latest_v2.pth.tar"
bash train_torch.sh "${OPTS[@]}" --resume auto --stop-after-epoch 1 --stop-after-task 2
cp "$OUT/latest_v2.pth.tar" "$OUT/replay_task2_epoch1.pth.tar"
bash train_torch.sh "${OPTS[@]}" --resume auto --stop-after-task 2
cp "$OUT/latest_v2.pth.tar" "$OUT/reference_task2_boundary.pth.tar"
bash train_torch.sh "${OPTS[@]}" --resume "$OUT/replay_task2_epoch1.pth.tar" --stop-after-task 2
"$PYTHON" ../../tools/check_ewc_recovery_v2.py "$OUT/reference_task2_boundary.pth.tar" "$OUT/latest_v2.pth.tar"
echo RECOVERY_VERIFICATION_PASSED_WITH_TOLERANCE
