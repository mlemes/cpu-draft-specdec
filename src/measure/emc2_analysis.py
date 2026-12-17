"""Audit joint C1 responses and reconstruct the six-domain development tables."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median, quantiles
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure.greedy_pairs import pair_results
from measure.emc2_run import sha, load_groups, schedule
from measure.stats import paired_bootstrap_ratio_ci


def verify_coverage(rows, ids, arms, repeats):
    actual = [(r["domain"], r["prompt_id"], r["arm"], r["repeat"]) for r in rows]
    expected = {(d, pid, arm, repeat) for d, group in ids.items() for pid in group
                for arm in arms for repeat in range(repeats)}
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("missing, duplicate or unexpected warm requests")


def summarize(pairs):
    by_id = defaultdict(list)
    for row in pairs:
        by_id[row["prompt_id"]].append(row)
    result = dict(n=len(pairs), prompts=len(by_id))
    for metric in ("decode_tps", "server_ms", "client_ms"):
        points = []
        for key in (metric, "base_" + metric):
            points.append([mean(r[key] for r in by_id[pid]) for pid in sorted(by_id)])
            values = [r[key] for r in pairs]
            result["mean_" + key] = mean(values)
            if key.endswith("_ms"):
                result["p50_" + key] = median(values)
                result["p95_" + key] = quantiles(values, n=100, method="inclusive")[94]
        # Keep all repeats for a sampled prompt together, pairing numerator and denominator.
        if metric != "decode_tps":
            points.reverse()
        result[metric] = paired_bootstrap_ratio_ci(*points, seed=0)
    for field in ("text_match", "token_match", "equal_length"):
        result[field] = sum(r[field] for r in pairs)
    result["client_wins"] = sum(r["client_ms"] < r["base_client_ms"] for r in pairs)
    result["faster_and_same_text"] = sum(r["client_ms"] < r["base_client_ms"] and r["text_match"]
                                          for r in pairs)
    return result


def audit(folder):
    m = json.loads((folder / "manifest.json").read_text())
    info = m["extra"]
    raw = Path(info["raw"]) / "responses.jsonl"
    metrics = folder / "metrics.jsonl"
    prompts = Path(m["files"][-1]["path"])
    for path, digest in ((raw, info["responses_sha256"]), (metrics, info["metrics_sha256"]),
                         (prompts, m["files"][-1]["sha256"])):
        if sha(path) != digest:
            raise ValueError(f"changed data file: {path}")
    groups = load_groups(prompts.parent, info["per_domain"])
    ids = {group[0].domain: {p.prompt_id for p in group} for group in groups}
    arms, repeats = list(info["commands"]), info["repeats"]
    rows = []
    with raw.open() as responses, metrics.open() as records:
        for line, record in zip(responses, records, strict=True):
            r = json.loads(line)
            if {k:v for k,v in r.items() if k not in ("tokens", "content")} != json.loads(record):
                raise ValueError("response and metric disagree")
            if not math.isclose(r["predicted_per_second"], 1000*(r["predicted_n"]-1)/r["predicted_ms"]):
                raise ValueError("unexpected decode convention")
            if not 0 <= r["draft_n_accepted"] <= r["draft_n"]:
                raise ValueError("invalid acceptance counts")
            rows.append(r)
    verify_coverage([r for r in rows if r["state"] == "warm"], ids, arms, repeats)
    expected_cold = {(rep, p.domain, p.prompt_id, arm) for rep in range(repeats)
                     for p in schedule(groups, rep)[0] for arm in arms}
    if {(r["repeat"], r["domain"], r["prompt_id"], r["arm"]) for r in rows
        if r["state"] == "cold"} != expected_cold:
        raise ValueError("incorrect cold schedule")
    grouped = defaultdict(list)
    lengths = {}
    for r in rows:
        key = (r["state"], r["domain"], r["arm"])
        grouped[key].append(r)
        lengths[key, r["prompt_id"], r["repeat"]] = r["predicted_n"]
    paired = defaultdict(list)
    for p in pair_results(rows):
        state, d, arm = p["state"], p["domain"], p["arm"]
        n, n0 = (lengths[(state, d, a), p["prompt_id"], p["repeat"]] for a in (arm, "none:0"))
        p["equal_length"] = n == n0
        paired[state,d,arm].append(p)
    result = {"run":m["run_id"], "status":info["status"], "rows":len(rows), "warm":{}, "cold":{}}
    for (state, d, arm), cell in sorted(grouped.items()):
        stats = dict(n=len(cell), prompt_ms=mean(r["prompt_ms"] for r in cell),
                     generation_ms=mean(r["predicted_ms"] for r in cell),
                     generated=mean(r["predicted_n"] for r in cell),
                     proposed=sum(r["draft_n"] for r in cell),
                     accepted=sum(r["draft_n_accepted"] for r in cell))
        stats.update(mean_client_ms=mean(r["client_ms"] for r in cell),
                     mean_decode_tps=mean(r["predicted_per_second"] for r in cell),
                     mean_server_ms=stats["prompt_ms"]+stats["generation_ms"])
        if arm != "none:0":
            group = paired[state,d,arm]
            if state == "warm" and repeats >= 5:
                stats.update(summarize(group))
                stats["client_by_repeat"] = []
                for rep in range(repeats):
                    part = [r for r in group if r["repeat"] == rep]
                    stats["client_by_repeat"].append(sum(r["base_client_ms"] for r in part) /
                                                     sum(r["client_ms"] for r in part))
            else:
                stats["text_match"] = sum(r["text_match"] for r in group)
                stats["token_match"] = sum(r["token_match"] for r in group)
        result[state].setdefault(d, {})[arm] = stats
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = audit(folder)
    (folder/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result["run"], result["status"], result["rows"], "checked")
