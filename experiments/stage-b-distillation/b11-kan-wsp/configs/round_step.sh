#!/usr/bin/env bash
# Fetch round R answers, commit them, score them, write and commit round R+1 briefs. Usage: round_step.sh R
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd); cd "$R"; C=experiments/stage-b-distillation/b11-kan-wsp/configs
r=$(printf %02d "$1"); L=/mnt/hdd1/cpu-draft-specdec/b11/q2/round$r.log
TRAILER=$'\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_018tPTJwoiNjcY6Gm4AKTWmK'
$C/fetch_round.sh "$1"; git add wsp-briefs && git commit -qm "data(b11): Q2 round-$1 answers$TRAILER"
$C/q2_round.sh "$1" > $L 2>&1
git add wsp-briefs && git commit -qm "data(b11): Q2 round-$(( $1 + 1 )) briefs$TRAILER"
grep -o '^[a-z0-9-]* round [0-9]*\|"budget_left": [0-9]*, "best": [0-9.]*' $L | paste - - ; grep -ci "error\|traceback" $L || true
