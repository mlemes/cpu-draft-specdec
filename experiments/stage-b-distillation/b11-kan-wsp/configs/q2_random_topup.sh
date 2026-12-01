#!/usr/bin/env bash
# Resume random-control sessions that ended with budget left (rejected candidates were not replaced before
# the fix in b11.py cmd_q2_random), then rewrite their final checkpoints. Usage: q2_random_topup.sh kb:1 ds:0 ...
set -euo pipefail
cd "$(dirname "$0")/../../../.."
P=/mnt/hdd1/cpu-draft-specdec/venv-train/bin/python; S=/mnt/hdd1/cpu-draft-specdec/b11/q2; K=/mnt/hdd1/cpu-draft-specdec/b11/ckpt
export OMP_NUM_THREADS=2 B11_THREADS=2 PYTHONPATH=src
for run in "$@"; do
  base=${run%%:*}; k=${run##*:}; st=$S/$base-edit-rand-s$k
  echo "== $(date -Iseconds) topup $base s$k"
  $P experiments/stage-b-distillation/b11-kan-wsp/configs/b11.py q2-random "$st"
  $P experiments/stage-b-distillation/b11-kan-wsp/configs/b11.py q2-final "$st" "$K/$base-edit-rand@$k.pt"
done
