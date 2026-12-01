#!/usr/bin/env bash
# Copy an editor's response file from its delegation worktree into wsp-briefs/.  Usage: fetch_response.sh TASK_ID RELPATH
set -euo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
src=/mnt/hdd1/nvme-offload/delegation-runs/$1/work/$2
python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$src" 2>/dev/null || echo "WARN: $2 is not plain JSON (parser will extract)"
cp "$src" "$R/$2"
