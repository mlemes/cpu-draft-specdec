#!/usr/bin/env bash
# Apply every Q1 editor answer in responses/q1/<editor>-<run>.json to kb-ref; skip outputs that exist.
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$R"
export PYTHONPATH=src
P=/mnt/hdd1/cpu-draft-specdec/venv-train/bin/python
K=/mnt/hdd1/cpu-draft-specdec/runs/b10/kan-bspline-20261126T020257Z/final.pt
OUT=/mnt/hdd1/cpu-draft-specdec/b11/ckpt
mkdir -p "$OUT"
for f in experiments/stage-b-distillation/b11-kan-wsp/responses/q1/*.json; do
  name=$(basename "$f" .json); ed=${name%-*}; run=${name##*-}
  o="$OUT/kb-grid-wsp-$ed@$run.pt"
  [ -f "$o" ] && continue
  echo "== $(date -Is) $name"
  "$P" experiments/stage-b-distillation/b11-kan-wsp/configs/b11.py q1-apply "$K" "$f" "$o" || echo "FAILED $name"
done
