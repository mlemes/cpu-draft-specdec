#!/usr/bin/env bash
set -euo pipefail
R=$(realpath "$1")
C=experiments/stage-b-distillation/b5-cache-behavior/configs
P=/mnt/hdd1/cpu-draft-specdec/venv-train/bin/python
export PYTHONPATH="$PWD/src:$PWD/third_party/llama.cpp/gguf-py:$PWD/$C"
export OMP_NUM_THREADS=6
exec 9>"$R/controller.lock"
flock -n 9 || exit 1
trap 'echo "Failed on line $LINENO at $(date -u)"' ERR
"$P" -u "$C/followup_data.py" "$R"
"$P" -u "$C/followup_fit.py" "$R"
"$P" -u "$C/followup_run.py" "$R"
