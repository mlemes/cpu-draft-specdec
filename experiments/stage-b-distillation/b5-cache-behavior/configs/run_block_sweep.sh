#!/usr/bin/env bash
# Run from the project root with the parent run directory. Safe to resume.
set -euo pipefail
R=$(realpath -e "$1")
C=experiments/stage-b-distillation/b5-cache-behavior/configs
P=/mnt/hdd1/cpu-draft-specdec/venv-train/bin/python
export PYTHONPATH="$PWD/src:$PWD/third_party/llama.cpp/gguf-py:$PWD/$C"
export OMP_NUM_THREADS=6
exec 8>>"$R/block-lengths.lock"
flock -n 8 || exit 1
exec 9>>"$R/controller.lock"
echo "Waiting for expert sweep $(date -u)"
flock 9
test -s "$R/expert-counts/final/summary.json" && test -s "$R/expert-counts/final/expert_counts.json" || {
    echo "Expert sweep incomplete, resume it first" >&2
    exit 1
}
echo "Starting block lengths $(date -u)"
mkdir -p "$R/block-lengths"
if [[ ! -e "$R/block-lengths/manifest.json" ]]; then
    bash "$C/build_followup.sh" "$R/block-lengths" live_sweep
fi
exec "$P" -u "$C/block_sweep.py" "$R"
