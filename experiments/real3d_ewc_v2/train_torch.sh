#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
GPU="${1:-0}"
shift || true
exec 9>.train_v2.lock
flock -n 9 || { echo "Another v2 training process is already running here" >&2; exit 1; }
PYTHON=/data/lxw/ENTER/envs/CL3AD/bin/python
export PYTHONPATH="../..${PYTHONPATH:+:$PYTHONPATH}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# An isolated port and the exact CL3AD interpreter avoid previous launch failures.
exec "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 ../../tools/train_val_ewc_v2.py "$@"
