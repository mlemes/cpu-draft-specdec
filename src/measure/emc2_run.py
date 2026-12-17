"""Paired C1 development probe. Use the frozen student and store every response locally."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from measure import a4_reference_draft as driver
from measure.manifest import write_manifest

HDD = Path("/mnt/hdd1/cpu-draft-specdec")
LLAMA = ROOT / "third_party/llama.cpp"
TARGET = HDD / "gguf/Qwen3-8B-Q4_K_M.gguf"
DRAFT = HDD / "gguf/students/ds-kd-pruned-json23-96M-Q8_0.gguf"
RESULTS = ROOT / "experiments/stage-c-end-to-end/c1-correctness/results"
PORT = 18427
ARMS = ["none:0", "cpu:2", "cpu:6", "cpu:4", "gpu:4", "ngram:4"]
GREEDY = dict(driver.MODES[0][1], n_predict=64, cache_prompt=False, return_tokens=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(groups, repeat):
    rng = random.Random(20261215 + repeat)
    cold = [g[repeat % len(g)] for g in groups]
    warm = [p for group in groups for p in group]
    rng.shuffle(cold)
    rng.shuffle(warm)
    return cold, warm


def observation(result, arm):
    if (result.get("truncated") or not isinstance(result.get("content"), str)
            or not result.get("tokens")):
        raise ValueError("missing generated text/IDs or truncated prompt")
    t = result["timings"]
    if arm == "none:0" and t.get("draft_n", 0):
        raise ValueError("target-only response unexpectedly drafted tokens")
    fields = {k: t[k] for k in ("prompt_n", "predicted_n", "prompt_ms", "predicted_ms", "predicted_per_second")}
    return dict(fields, content=result["content"], tokens=result["tokens"],
                draft_n=t.get("draft_n", 0), draft_n_accepted=t.get("draft_n_accepted", 0),
                stop_type=result.get("stop_type"))


def machine():
    return dict(swap=[s for s in Path("/proc/vmstat").read_text().splitlines() if s.startswith("pswp")],
                gpu=subprocess.check_output(["nvidia-smi"], text=True))


def model_layout(path):
    sys.path.insert(0, str(LLAMA / "gguf-py"))
    import gguf
    tensors = gguf.GGUFReader(str(path)).tensors
    stored = sum(t.n_bytes for t in tensors)
    embed = next(t for t in tensors if t.name == "token_embd.weight")
    return dict(gguf_tensor_bytes=stored, estimated_dense_bytes_per_token=stored - embed.n_bytes
                + embed.n_bytes // int(embed.shape[-1]), runtime_repacked_bytes=None)


def load_groups(folder, n):
    manifest = json.loads((folder / "prompts_manifest.json").read_text())
    if manifest["status"] != "development" or manifest["normalized_substring_collisions"] != 0:
        raise ValueError("need checked development prompts")
    paths = []
    for info in manifest["files"].values():
        path = folder / info["file"]
        if sha(path) != info["sha256"]:
            raise ValueError(f"prompt digest mismatch: {path}")
        paths.append(path)
    groups = [g[:n] for g in driver.load_prompt_files(paths)]
    if (len(groups) != 6 or any(len(g) != n for g in groups)
            or len({p.prompt_id for g in groups for p in g}) != n * len(groups)):
        raise ValueError("incomplete or duplicate workload")
    return groups


def collect(cmd, log, cold, warm, repeat, arm, raw, metrics):
    if not driver._port_free(PORT):
        raise RuntimeError("port busy")
    with log.open("xb") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=f, start_new_session=True)
        try:
            error = driver._wait_for_health(proc, PORT, lambda: False)
            if error:
                raise RuntimeError(error)
            proposed = 0
            for state, items in (("cold", cold), ("prime", warm[:2]), ("warm", warm)):
                for p in items:
                    if state == "cold":
                        # Stream a 192 MiB allocation (one write per cache line or more).
                        buf = b'x' * (192 * 1024**2)
                        del buf
                    seed = 1234 + p.index
                    start = time.perf_counter_ns()
                    result = driver._post_completion(PORT, dict(GREEDY, seed=seed, prompt=p.prompt))
                    ms = (time.perf_counter_ns() - start) / 1e6
                    if state == "prime":
                        continue
                    row = dict(domain=p.domain, prompt_id=p.prompt_id, repeat=repeat, state=state,
                               arm=arm, seed=seed, client_ms=ms, **observation(result, arm))
                    proposed += row["draft_n"]
                    raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                    for key in ("content", "tokens"):
                        row.pop(key)
                    metrics.write(json.dumps(row) + "\n")
            if arm != "none:0" and proposed == 0:
                raise ValueError(f"inactive speculation for {arm}")
        finally:
            driver._stop_server(proc)


def finalize(out, ref):
    info = ref["extra"]
    info.update(end=machine(), end_utc=datetime.now(timezone.utc).isoformat(),
                responses_sha256=sha(Path(info["raw"])/"responses.jsonl"),
                metrics_sha256=sha(out/"metrics.jsonl"))
    (out/"manifest.json").write_text(json.dumps(ref, indent=2)+"\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("--smoke", action="store_true", help="One prompt per domain, no reporting")
    args = ap.parse_args()
    os.chdir(ROOT)
    os.sched_setaffinity(0, range(6))
    count, repeats = (1, 1) if args.smoke else (100, 5)
    groups = load_groups(args.prompts, count)
    run = ("smoke-" if args.smoke else "dev-") + datetime.now(timezone.utc).strftime("emc2-%Y%m%dT%H%M%SZ")
    archive = HDD / "runs" / run
    out = RESULTS / run if not args.smoke else archive / "results"
    archive.mkdir(exist_ok=False)
    out.mkdir(exist_ok=False)
    print(out, flush=True)
    commands = {arm: driver.build_server_cmd(llama_server=str(driver.DEFAULT_LLAMA_SERVER),
                target=TARGET, draft=DRAFT, port=PORT, draft_threads=6,
                item=driver.parse_plan(arm+":all")[0]) + ["-t", "6", "-tb", "6"] for arm in ARMS}
    flags = (LLAMA / "build/CMakeCache.txt").read_text().splitlines()
    metadata = dict(status="smoke" if args.smoke else "development", raw=str(archive),
                    limitations="SMT on, no CAT or MBA isolation, desktop GPU clients, unsealed C1 probe",
                    cat_mask=None, mba=None, affinity=sorted(os.sched_getaffinity(0)), threads=6,
                    context=2048, sampler=GREEDY, seed="1234 + within-domain index", repeats=repeats,
                    per_domain=count, commands=commands, start=machine(),
                    llama_commit=subprocess.check_output(["git", "-C", LLAMA, "rev-parse", "HEAD"], text=True).strip(),
                    patch_sha256=hashlib.sha256(subprocess.check_output(["git", "-C", LLAMA, "diff"])).hexdigest(),
                    build=[s for s in flags if s.startswith(("CMAKE_BUILD_TYPE:", "CMAKE_CUDA_ARCHITECTURES:",
                           "GGML_CUDA:", "GGML_NATIVE:", "LLAMA_CURL:","CMAKE_CUDA_HOST_COMPILER:"))],
                    source={p.name:sha(p) for p in (Path(__file__), Path(driver.__file__), ROOT/"src/data/emc2_prompts.py")},
                    models={q:model_layout(p) for p,q in ((TARGET,"Q4_K_M"),(DRAFT,"Q8_0"))},
                    prompts=json.loads((args.prompts/"prompts_manifest.json").read_text()))
    ref = write_manifest(out, run_id=run, files=[TARGET, DRAFT, driver.DEFAULT_LLAMA_SERVER,
                         args.prompts/"prompts_manifest.json"], extra=metadata)
    if [f["sha256"] for f in ref["files"][:2]] != [
        "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
        "f615c0d91900a51fde2cf6fb7572927c62e04c3fee693c588afe72e4f53d1620"]:
        raise ValueError("not the frozen GGUF pair")
    with (archive/"responses.jsonl").open("x", buffering=1) as raw, (out/"metrics.jsonl").open("x", buffering=1) as metrics:
        for repeat in range(repeats):
            cold, warm = schedule(groups, repeat)
            for arm in ARMS[repeat:] + ARMS[:repeat]:
                print(datetime.now(timezone.utc), repeat, arm, flush=True)
                log = archive / f"{repeat}-{arm}.log"
                collect(commands[arm], log, cold, warm, repeat, arm, raw, metrics)
    finalize(out, ref)
    print("complete", run)


if __name__ == "__main__":
    main()
