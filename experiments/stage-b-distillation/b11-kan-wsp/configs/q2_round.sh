#!/usr/bin/env bash
# Score round R of every Q2 editor run and write the round R+1 briefs.
# Usage: q2_round.sh R [RUN ...]   (default runs: kb-s0..4 ds-s0..4); two runs score in parallel.
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd); cd "$R"
export PYTHONPATH=src OMP_NUM_THREADS=3 B11_THREADS=3
P=/mnt/hdd1/cpu-draft-specdec/venv-train/bin/python
C=experiments/stage-b-distillation/b11-kan-wsp/configs/b11.py
S=/mnt/hdd1/cpu-draft-specdec/b11/q2
r=$(printf %02d "$1"); n=$(printf %02d $(( $1 + 1 ))); shift
runs=("$@"); [ ${#runs[@]} -gt 0 ] || runs=(kb-s0 kb-s1 kb-s2 kb-s3 kb-s4 ds-s0 ds-s1 ds-s2 ds-s3 ds-s4)
one() {
  run=$1; base=${run%-s*}; k=${run#*-s}; st=$S/$base-edit-wsp-s$k
  resp=wsp-briefs/q2/$run/round$r.response.json
  [ -f "$resp" ] || { echo "$run: no $resp"; return; }
  echo "$run round $r: $($P $C q2-round "$st" "$resp" 2>&1 | tail -1)"
  $P $C q2-brief "$st" wsp-briefs/q2/$run/round$n.txt > /dev/null
}
export -f one; export S P C r n
printf '%s\n' "${runs[@]}" | xargs -P 2 -I{} bash -c 'one {}'
