"""CPU draft depth/precision probe. Requires operator-provisioned, disjoint resctrl."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess as sp
import sys
import time

from measure.draft_cache import GROUP_NAME, WAYS, check_group, sample, traffic_per_token
from measure.manifest import write_manifest
from measure.resctrl import Resctrl
from measure.stats import bootstrap_ci, paired_bootstrap_ratio_ci

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LLAMA = ROOT / "third_party/llama.cpp"
A0 = ROOT / "experiments/stage-a-feasibility/a0-counter-validation/results/a0-20261121T004958Z/summary.json"
SEED = 1234


def check_host(rc):
    if not json.loads(A0.read_text())["passed"]:
        raise RuntimeError("A0 counter validation required")
    if not rc.root.is_mount() or not any(line.split()[1:3] == [str(rc.root), "resctrl"]
                                         for line in Path("/proc/mounts").read_text().splitlines()):
        raise RuntimeError("operator must mount resctrl and provision draftbench")
    check_group(rc, 14)
    for name in ("tasks", "schemata"):
        if not os.access(rc.root / GROUP_NAME / name, os.W_OK):
            raise RuntimeError(f"operator must grant access to draftbench/{name}")
    cpu = Path("/sys/devices/system/cpu")
    if (cpu / "smt/active").read_text().strip() != "0" or not set(range(6)) <= os.sched_getaffinity(0):
        raise RuntimeError("need SMT off and CPUs 0-5 available")
    cpus = [cpu / f"cpu{i}" for i in range(6)]
    if len({(p / "topology/core_id").read_text() for p in cpus}) != 6 or any(
            (p / "cpufreq/scaling_governor").read_text().strip() != "performance" for p in cpus):
        raise RuntimeError("need six physical CPUs at performance governor")
    if any(p.name != GROUP_NAME and (p / "schemata").exists() for p in rc.root.iterdir()):
        raise RuntimeError("unexpected additional allocation group")


def swap():
    return {k: int(v) for k, v in map(str.split, Path("/proc/vmstat").read_text().splitlines())
            if k in ("pswpin", "pswpout")}


def measure(proc, rc, trace):
    def send(s):
        print(s, file=proc.stdin, flush=True)

    def receive():
        return json.loads(proc.stdout.readline())

    send(json.dumps(trace))
    if receive() != "prefill":
        raise ValueError("worker out of sync")
    tasks = set((rc.root / GROUP_NAME / "tasks").read_text().split())
    if not tasks or tasks != {p.name for p in Path(f"/proc/{proc.pid}/task").iterdir()}:
        raise RuntimeError("worker group membership changed")
    swap_start = swap()
    start = sample(rc)
    send("go")
    pre = receive()
    middle = sample(rc)
    send("go")
    dec = receive()
    end = sample(rc)
    swap_end = swap()
    ids = trace["tokens"]
    pred = dec["predicted"]
    if len(pred) != len(ids) or pre["prefill_us"] <= 0 or dec["decode_us"] <= 0:
        raise ValueError("invalid worker response")
    # The final prefill logit predicts reference[0]. Exactly N-1 single-token forwards follow.
    n = len(ids) - 1
    return dict(id=trace["id"], domain=trace["domain"], prompt_n=trace["prompt_n"], decode_n=n,
                swap_start=swap_start, swap_end=swap_end,
                counters=[start, middle, end], prefill_us=pre["prefill_us"],
                prefill_mbm_B_per_token=traffic_per_token(start[0], middle[0], trace["prompt_n"]),
                decode_us_per_token=dec["decode_us"]/n,
                decode_mbm_B_per_token=traffic_per_token(middle[0], end[0], n),
                decode_end_llc_bytes=end[1], top1_matches=sum(a == b for a, b in zip(ids, pred)),
                positions=len(ids), predicted=pred)


def prime_counters(rc):
    """Generate traffic before the first sample, never during a timed phase."""
    cmd = [sys.executable, "-m", "measure.exec_in_group", rc.root / GROUP_NAME / "tasks",
           "--", "taskset", "-c", "2", sys.executable, "-c",
           "a=bytearray(4*1024*1024); b=bytearray(len(a))\nwhile True: a[:]=b"]
    with sp.Popen(cmd) as helper:
        try:
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and helper.poll() is None:
                time.sleep(0.05)
                try:
                    sample(rc)
                    return
                except ValueError as error:
                    if "Unavailable" not in str(error):
                        raise
            raise RuntimeError("resctrl did not become readable")
        finally:
            helper.kill()
            helper.wait()


def schedule(models):
    """Keep allocations nested as they grow. Randomize models within each repeat."""
    rng = random.Random(SEED)
    for ways in WAYS:
        for repeat in range(5):
            order = list(models)
            rng.shuffle(order)
            for name in order:
                yield repeat, name, ways


def acquire(rc, binary, log, model, traces, ways, repeat, emit):
    check_group(rc, 14)
    mask = (1 << ways) - 1
    rc.set_l3_mask(GROUP_NAME, mask)
    try:
        check_group(rc, ways)
        cmd = [sys.executable, "-m", "measure.exec_in_group", rc.root / GROUP_NAME / "tasks",
               "--", "taskset", "-c", "0-5", binary, model["path"]]
        with log.open("x") as err, sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=err,
                                            text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")) as proc:
            try:
                ready = json.loads(proc.stdout.readline())
                if ready["model_bytes"] != model["stored_tensor_bytes"]:
                    raise RuntimeError("unexpected runtime tensor byte count")
                prime_counters(rc)
                for state, trace in [("first", traces[0])] + [("warm", t) for t in traces]:
                    emit(dict(ways=ways, mask=hex(mask), repeat=repeat, state=state,
                              **measure(proc, rc, trace)))
                proc.stdin.close()
                if proc.wait(timeout=30):
                    raise RuntimeError(f"probe failed, see {log}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        check_group(rc, ways)
    finally:
        rc.set_l3_mask(GROUP_NAME, 0x3fff)


def summarize(rows):
    cells = {}
    for row in rows:
        if row["state"] == "warm":
            k = (row["model"], row["ways"], row["id"])
            cells.setdefault(k, []).append(row)
    for cell in cells.values():
        cell.sort(key=lambda r: r["repeat"])
        if [r["repeat"] for r in cell] != list(range(5)):
            raise ValueError("unpaired repeats")
    out = []
    for (model, ways, key), cell in sorted(cells.items()):
        def values(field, group=cell):
            return [row[field] for row in group]
        summary = {field: bootstrap_ci(values(field)) for field in
                   ("decode_us_per_token", "decode_mbm_B_per_token", "decode_end_llc_bytes")}
        # Isolate precision at fixed depth and depth at fixed precision.
        depth, quant = model.split("-")
        controls = [depth + "-Q8_0", "L12-" + quant] if depth != "paper" else ["L12-Q8_0"]
        for control in controls:
            if control == model:
                continue
            baseline = cells[control, ways, key]
            summary["latency_ratio_vs_" + control] = paired_bootstrap_ratio_ci(
                values("decode_us_per_token"), values("decode_us_per_token", baseline))
        out.append(dict(model=model, ways=ways, id=key, domain=cell[0]["domain"],
                        matches=values("top1_matches"), positions=cell[0]["positions"], **summary))
    return out


def main(directory):
    rc = Resctrl()
    check_host(rc)
    meta = json.loads((directory / "manifest.json").read_text())["extra"]
    binary = directory / "draft_probe"
    inputs = directory / "traces.json"
    models = meta["models"]
    for path, digest in [(inputs, meta["traces_sha256"])] + [
            (Path(m["path"]), m["sha256"]) for m in models.values()]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"changed artifact {path}")
    traces = json.loads(inputs.read_text())
    if len(traces) != 32 or len(meta["screened_training_sources"]) != 7 or any(
            t["prompt_n"] + len(t["tokens"]) - 1 > 2048 for t in traces):
        raise ValueError("unexpected trace or screening manifest")
    prefix = "width-" if meta.get("sweep") == "ffn_width" else "depth-"
    run = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw = directory.parent / run
    raw.mkdir()
    results = HERE.parent / "results" / run
    results.mkdir()
    git = ["git", "-C", LLAMA]
    cache = LLAMA / "build/CMakeCache.txt"
    files = [Path(__file__), HERE / "draft_probe.cpp", binary, directory / "manifest.json",
             inputs, A0, cache, ROOT / "src/measure/draft_cache.py", LLAMA / "build/bin/libllama.so",
             LLAMA / "build/bin/libggml-cpu.so"]
    extra = dict(**meta, raw=str(raw), threads=6, affinity="0-5", ways=WAYS, seed=SEED, repeats=5,
                 sampler="argmax on archived target prefixes", gamma=None, context_capacity=2048,
                 repack=False, batch=1, swap_start=swap(), phase="acquiring",
                 root_schema=(rc.root / "schemata").read_text(),
                 group_schema=(rc.root / GROUP_NAME / "schemata").read_text(),
                 gpu=sp.check_output(["nvidia-smi"], text=True),
                 gpu_free_mib=sp.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                               "--format=csv,noheader,nounits"], text=True).strip(),
                 build_flags=[line for line in cache.read_text().splitlines()
                              if line.startswith(("GGML_", "CMAKE_BUILD_TYPE:", "CMAKE_CUDA_ARCHITECTURES:"))],
                 runtime_commit=sp.check_output(git + ["rev-parse", "HEAD"], text=True).strip(),
                 patch_sha256=hashlib.sha256(sp.check_output(git + ["diff", "HEAD"])).hexdigest())
    extra["initial_llc_bytes"] = rc.read_occupancy(GROUP_NAME)
    extra["order"] = "ascending CAT ways, shuffled models within each repeat"
    extra["stage"] = "development CPU teacher forcing"
    manifest = write_manifest(results, run_id=run, files=files, extra=extra)
    rows = []
    with (results / "metrics.jsonl").open("x") as metrics, (raw / "predictions.jsonl").open("x") as log:
        for repeat, name, ways in schedule(models):
            def emit(row):
                row["model"] = name
                print(json.dumps(row), file=log, flush=True)
                row.pop("predicted")
                print(json.dumps(row), file=metrics, flush=True)
                rows.append(row)
            check_host(rc)
            acquire(rc, binary, raw / f"{repeat}-{name}-{ways}.log", models[name],
                    traces if ways == 14 else traces[:2], ways, repeat, emit)
    check_host(rc)
    extra["swap_end"] = swap()
    (results / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")
    manifest["extra"] = dict(extra, phase="complete")
    (results / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main(args.directory.resolve())
