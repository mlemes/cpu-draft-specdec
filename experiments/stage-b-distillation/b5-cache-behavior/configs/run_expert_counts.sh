#!/usr/bin/env bash
# Start at the repository root. Wait for the parent acquisition to release its lock.
set -euo pipefail
R=$(realpath -e "$1")
C=experiments/stage-b-distillation/b5-cache-behavior/configs
P=/mnt/hdd1/cpu-draft-specdec/venv-train/bin/python
export PYTHONPATH="$PWD/src:$PWD/third_party/llama.cpp/gguf-py:$PWD/$C"
export OMP_NUM_THREADS=6
exec 8>>"$R/expert-counts.lock"
flock -n 8 || exit 1
exec 9>>"$R/controller.lock"
echo "Waiting for parent run $(date -u)"
flock 9
test -s "$R/final/summary.json" || { echo "Parent run incomplete, resume it first"; exit 1; }
echo "Starting expert counts $(date -u)"
exec "$P" -u "$C/extend_experts.py" "$R"
