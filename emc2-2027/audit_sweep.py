"""Reproduce the progressive sweep's warm comparisons from published metrics."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from measure.stats import bootstrap_ci, paired_bootstrap_ratio_ci

RUN = ROOT / "experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216"
ARMS = ("target", "shared", "selected", "random")


def load(stem):
    return json.loads((RUN / (stem + ".json")).read_text())


def audit():
    manifest = load("manifest")["extra"]
    ids = manifest["order"]
    rows = list(map(json.loads, (RUN / "metrics.jsonl").read_text().splitlines()))
    warm = [r for r in rows if r["state"] == "warm"]
    cells = {(r["arm"], r["id"], r["repeat"]): r for r in warm}
    pairs = [(i, j) for i in ids for j in range(5)]
    if (len(set(ids)) != 60 or len(warm) != 1200 or len(cells) != 1200
            or Counter((r["arm"], r["repeat"]) for r in rows if r["state"] == "first")
            != Counter((a, j) for a in ARMS for j in range(5)) or len(rows) != 1220):
        raise ValueError("Incomplete or duplicate request grid")

    def times(arm, field="client_ms"):
        return [mean(cells[arm, i, j][field] for j in range(5)) for i in ids]

    for arm in ARMS:
        obs = [cells[arm, i, j] for i, j in pairs]
        if (any(r["length"] != 64 or len(r["counters"]) != 3 for r in obs)
                or len({(r["id"], r["sequence_sha256"]) for r in obs}) != 60):
            raise ValueError(f"Unexpected length, sample count or repeat instability in {arm}")
        same = sum(cells[arm, i, j]["sequence_sha256"] == cells["target", i, j]["sequence_sha256"]
                   for i, j in pairs)
        proposed = sum(r["proposed"] for r in obs)
        result = dict(exact_token_sequences=same, requests=len(obs),
                      draft_acceptance=sum(r["accepted"] for r in obs) / proposed if proposed else None,
                      p95_ms=sorted(r["client_ms"] for r in obs)[284],
                      paired_client_ratio=paired_bootstrap_ratio_ci(times("target"), times(arm)),
                      swap_requests=sum(r["swap_start"] != r["swap_end"] for r in obs))
        for field in ("prefill_ms", "decode_ms", "client_ms"):
            result[field] = bootstrap_ci(times(arm, field))
        if json.loads(json.dumps(result)) != load("summary")[arm]:
            raise ValueError(f"Summary mismatch for {arm}")
        print(arm, "matched prompts", same // 5, "restart rows",
              sum(bool(r.get("after_restart")) for r in obs), "target/arm", result["paired_client_ratio"])

    # Keep complete matched sets for the sensitivity calculation, without imputing dropped cells.
    clean = [(i, j) for i, j in pairs if all(not cells[a, i, j].get("after_restart")
             and cells[a, i, j]["swap_start"] == cells[a, i, j]["swap_end"] for a in ARMS)]
    print("Unflagged four-arm sets", len(clean), "prompts", len({i for i, j in clean}))
    for base, arm in (("shared", "selected"), ("random", "selected"),
                      ("target", "shared"), ("target", "selected")):
        def total(a):
            return sum(cells[a, i, j]["client_ms"] for i, j in clean)
        print(f"{base}/{arm}", paired_bootstrap_ratio_ci(times(base), times(arm)),
              "unflagged ratio", total(base) / total(arm))
    print("Warm pairs by workload, target/shared, target/selected, selected matches")
    for d in sorted({r["domain"] for r in warm}):
        keys = [(i, j) for i, j in pairs if cells["target", i, j]["domain"] == d]
        def ms(a):
            return sum(cells[a, i, j]["client_ms"] for i, j in keys)
        matches = sum(cells["target", i, j]["sequence_sha256"] == cells["selected", i, j]["sequence_sha256"]
                      for i, j in keys)
        print(d, len(keys), round(ms("target") / ms("shared"), 3),
              round(ms("target") / ms("selected"), 3), matches // 5)
    def same(a,b,i,j):
        return cells[a,i,j]['sequence_sha256']==cells[b,i,j]['sequence_sha256']

    probes = json.loads((RUN.parent/'followup-20261217/first-differences.json').read_text())
    if not all(same('shared','selected',i,j) for i,j in pairs):
        raise ValueError('shared and selected disagree')
    for arm in ('shared','selected','random'):
        matches = {i for i in ids if same('target',arm,i,0)}
        other = {i for i in ids if cells['target',i,0]['domain'] not in ('json','math','python')}
        for group in (matches,other):
            def total(a):
                return sum(cells[a,i,j]['client_ms'] for i,j in pairs if i in group)
            print(arm,len(group),'prompts, target/arm',total('target')/total(arm))
        data = [x for x in probes if x['arm']==arm]
        if len(data)!=len(ids)-len(matches) or {x['id'] for x in data}!=set(ids)-matches:
            raise ValueError('incorrect probe population')
        for x in data:
            if (not x['reproduced'] or x['sequential']['first']==x['live']['first']
                    or x['batch_sufficient']!=(x['batch']['first']==x['live']['first'])
                    or not 0<=x['index']<x['size']<=5 or not 0<x['at']<64):
                raise ValueError('inconsistent first difference')
        print(arm,'batch reproduced live choice',sum(x['batch_sufficient'] for x in data),'of',len(data))
    screens = load("screens")
    for name, screen in screens.items():
        main = screen["summary"]["main"]
        if (len(main["by_prompt"]) != 60 or abs(mean(main["by_prompt"].values()) - main["score"][0]) > 1e-10
                or main["traffic_ratio"][2] >= 1 or screen["active_estimate"] > 84 * 2**20):
            raise ValueError(f"Check score or eligibility for {name}")
    print("Eligible screens", len(screens), "final selection", load("selection")["routing"]["winner"])


if __name__ == "__main__":
    audit()
