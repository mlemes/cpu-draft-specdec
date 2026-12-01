#!/usr/bin/env bash
# Q2 controls, one job at a time on 2 threads: random-edit sessions (same budget, same caps) then KD references.
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd); cd "$R"
export PYTHONPATH=src OMP_NUM_THREADS=2 B11_THREADS=2
P=/mnt/hdd1/cpu-draft-specdec/venv-train/bin/python; C=experiments/stage-b-distillation/b11-kan-wsp/configs/b11.py
S=/mnt/hdd1/cpu-draft-specdec/b11/q2; K=/mnt/hdd1/cpu-draft-specdec/b11/ckpt
KB=/mnt/hdd1/cpu-draft-specdec/runs/b10/kan-bspline-20261126T020257Z/final.pt
DS=/mnt/hdd1/cpu-draft-specdec/runs/b10/ds-cont-20261126T071130Z/final.pt
for base in kb ds; do for k in 0 1 2 3 4; do
  st=$S/$base-edit-rand-s$k; out=$K/$base-edit-rand@$k.pt
  [ -f $out ] && continue
  echo "== $(date -Iseconds) rand $base s$k"; $P $C q2-random $st | tail -1 && $P $C q2-final $st $out
done; done
for base in kb ds; do par=$KB; [ $base = ds ] && par=$DS; for k in 0 1 2 3 4; do
  out=$K/$base-edit-kd@$k.pt; [ -f $out ] && continue
  echo "== $(date -Iseconds) kd $base s$k"; $P $C kd $par $out --seed $k
done; done
echo "== $(date -Iseconds) controls done"
