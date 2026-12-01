"""Add b10/b11 training runs to the b11 checkpoint manifest as "<arm>@<seed>" -> final.pt.

Run directories are /mnt/hdd1/cpu-draft-specdec/runs/b10/<arm>[-s<k>]-<UTC timestamp>; no -s suffix means seed 0.
Directories without final.pt, marked -crashed or failed-*, are skipped. Usage: python add_runs_manifest.py CKPTS.json
"""
import json
import re
import sys
from pathlib import Path

RUNS = Path("/mnt/hdd1/cpu-draft-specdec/runs/b10")
PAT = re.compile(r"^(?P<arm>.+?)(?:-s(?P<seed>\d+))?-(?P<ts>\d{8}T\d{6}Z)$")

manifest_path = Path(sys.argv[1])
manifest = json.loads(manifest_path.read_text())
for d in sorted(RUNS.iterdir()):
    m = PAT.match(d.name)
    if not m or d.name.startswith("failed-") or not (d / "final.pt").is_file():
        continue
    key = f"{m['arm']}@{int(m['seed'] or 0)}"
    if key in manifest and manifest[key] != str(d / "final.pt"):
        print(f"skip duplicate {key}: {d.name}")
        continue
    manifest[key] = str(d / "final.pt")
manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
print(len(manifest), "keys")
