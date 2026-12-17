#!/usr/bin/env bash
# Launch from the repository root with a prepared HDD working directory.
set -euo pipefail
W=$(realpath "$1")
C=experiments/stage-b-distillation/b5-cache-behavior/configs
P=/mnt/hdd1/cpu-draft-specdec/venv-train/bin/python
export PYTHONPATH="$PWD/src:$PWD/third_party/llama.cpp/gguf-py:$PWD/$C"
export OMP_NUM_THREADS=6
exec 9>"$W/controller.lock"
flock -n 9 || exit 1
trap 'echo "Failed on line $LINENO at $(date -u)"' ERR
echo "Resuming teacher labels $(date -u)"
"$P" -u "$C/label_sweep.py" "$W"
echo "Starting validation $(date -u)"
"$P" -u "$C/progressive_run.py" "$W"
echo "Completed $(date -u)"
