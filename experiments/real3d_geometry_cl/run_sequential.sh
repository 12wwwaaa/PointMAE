#!/usr/bin/env bash
set -euo pipefail
cd /data/lxw/C3DAD
RUN=experiments/real3d_geometry_cl/runs/sequential_seed42_v1
mkdir -p "$RUN"
nohup env CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /data/lxw/ENTER/envs/CL3AD/bin/python -u tools/train_val_geometry_cl.py \
  --config experiments/real3d_geometry_cl/config.sequential.yaml --resume auto \
  >> "$RUN/console.log" 2>&1 < /dev/null &
printf 'STARTED_LAUNCH_PID=%s\n' "$!"
