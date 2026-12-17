"""Reconstruct the WIP exhibits from the frozen six-workload C1 development run."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/data")]
from emc2_prompts import A4, HDD, verify_inputs, sha
from collections import defaultdict
from statistics import mean
from measure.stats import paired_bootstrap_ratio_ci
from measure.emc2_analysis import audit
from measure.emc2_run import RESULTS

RUN = RESULTS / "dev-emc2-20261215T162239Z"
LABELS = {"general":"English", "pt_fin":"Copom", "json":"JSON", "code":"Python",
          "math":"Math", "translation":"EN to PT"}


def overlap(path):
    docs = {json.loads(line)["text"] for line in path.read_text().splitlines()}
    rows = list(map(json.loads, (A4/"prompts_json.jsonl").read_text().splitlines()))
    return sum(r["prompt"] + r["heldout"] + "<|im_end|>" in docs for r in rows)


def screen():
    prompts = HDD / "runs/emc2-20261215/prompts"
    source = json.loads((prompts/"prompts_manifest.json").read_text())
    rows = []
    for info in source["files"].values():
        file = prompts / info["file"]
        if sha(file) != info["sha256"]:
            raise ValueError(file)
        rows.extend(map(json.loads, file.read_text().splitlines()))
    if len(rows) != 600 or verify_inputs(rows) != source["teacher_inputs"]:
        raise ValueError("workload or input mismatch")
    counts = [overlap(p/"json.jsonl") for p in (HDD/"corpora/train", prompts.parent/"corrected-train")]
    if counts != [91, 0]:
        raise ValueError(counts)
    print("Historical / rebuilt A4 pairs", counts, "screened development prompts", len(rows))


def contrasts():
    """Confirm when repeated strings can be counted once and compute secondary contrasts."""
    by_id = defaultdict(list)
    with (HDD / "runs" / RUN.name / "responses.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["state"] == "warm":
                by_id[r["prompt_id"], r["arm"]].append(r)
    if any(len({(r["content"], tuple(r["tokens"])) for r in block}) != 1 for block in by_id.values()):
        raise ValueError("repeat agreement changed")
    ids = sorted(pid for pid,a in by_id if a=="none:0")
    def times(arm, domain):
        return [mean(r["client_ms"] for r in by_id[pid,arm]) for pid in ids
                if by_id[pid,arm][0]["domain"] == domain]
    print("JSON 4/6 client time", paired_bootstrap_ratio_ci(times("cpu:4","json"),times("cpu:6","json")))
    for arm in ("cpu:2","cpu:4","cpu:6","gpu:4","ngram:4"):
        equal = [pid for pid in ids if by_id[pid,arm][0]["content"] == by_id[pid,"none:0"][0]["content"]]
        print(arm, len(equal), "text matches. Different IDs among these:",
              [pid for pid in equal if by_id[pid,arm][0]["tokens"] != by_id[pid,"none:0"][0]["tokens"]])
    for arms in (("cpu:4",)*3, ("cpu:2","cpu:2","cpu:6")):
        print("Replay", arms, sum(sum(times(a, d)) for a,d in zip(arms, ("general","pt_fin","json"))) * 5 / 1000)
    print("Above 2 s", sum(r["client_ms"]>2000 for rows in by_id.values() for r in rows))


def tables(summary):
    if summary["status"] != "development" or summary["rows"] != 18180:
        raise ValueError("requires the complete development acquisition")
    rows = {name:[] for name in ("Timing", "Latency", "Placement", "Agreement", "Cold")}

    def add(table, *fields):
        rows[table].append(" & ".join(map(str, fields)) + r" \\")

    def interval(t):
        return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"

    for domain, label in LABELS.items():
        group = summary["warm"][domain]
        short, long = group["cpu:2"], group["cpu:6"]
        for gamma, cell in [(2,short), (4,group["cpu:4"]), (6,long)]:
            add("Timing", label if gamma==2 else "", gamma,
                f"{cell['decode_tps'][0]:.2f}", f"{cell['server_ms'][0]:.2f}",
                interval(cell["client_ms"]))
        add("Latency", label, *(round(c["mean_"+base+"client_ms"]) for c,base in
            [(short, "base_"), (short,""), (long,"")]),
            round(short["p95_base_client_ms"]), round(short["p95_client_ms"]), round(long["p95_client_ms"]))
        add("Placement", label, f"{short['mean_base_decode_tps']:.1f}",
            *(f"{group[a]['decode_tps'][0]:.2f}" for a in ("cpu:4","gpu:4","ngram:4")))
        add("Agreement", label, *(group[k]["text_match"] // 5 for k in
             ("cpu:2","cpu:4","cpu:6","gpu:4","ngram:4")))
        add("Cold", label, *(round(summary["cold"][domain][k]["mean_client_ms"])
                             for k in ("none:0","cpu:2","cpu:6")))
    return "".join("\\newcommand{\\%sRows}{%%\n%s\n}\n" % (key,"\n".join(lines))
                   for key, lines in rows.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.screen:
        screen()
    else:
        summary = audit(RUN)
        if json.loads(json.dumps(summary)) != json.loads((RUN/"summary.json").read_text()):
            raise SystemExit("archived summary differs")
        contrasts()
        path = Path(__file__).with_name("numbers.tex")
        if args.write:
            path.write_text(tables(summary))
        elif path.read_text() != tables(summary):
            raise SystemExit("manuscript tables differ")
        print("Checked", summary["rows"], "observations and all table cells")
