#!/usr/bin/env bash
# Copy every editor response for round R from the delegation worktrees (newest wins). Usage: fetch_round.sh R
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd); r=$(printf %02d "$1")
for run in kb-s0 kb-s1 kb-s2 kb-s3 kb-s4 ds-s0 ds-s1 ds-s2 ds-s3 ds-s4; do
  rel=wsp-briefs/q2/$run/round$r.response.json
  src=$(ls -t /mnt/hdd1/nvme-offload/delegation-runs/*/work/$rel 2>/dev/null | head -1)
  [ -n "$src" ] && cp "$src" "$R/$rel" || echo "missing $run"
done
