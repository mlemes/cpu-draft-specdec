"""Repeat the B5 distillation schedule with wider SwiGLU layers, one GPU job at a time."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

from run_depth import check_host, swap
from measure.draft_cache import GROUP_NAME, sample
from measure.resctrl import Resctrl

H = Path("/mnt/hdd1/cpu-draft-specdec")
BASE = H / "runs/b2/kd-pruned-prose45json23-20261122T105044Z"
RANK = "experiments/stage-a-feasibility/a5-vocab-coverage/results/a5-20261121T011928Z/ranking.json"


def train(directory, width):
    rc = Resctrl()
    check_host(rc)
    base = json.loads((BASE / "manifest.json").read_text())
    for folder, digest in base["data_index_sha256"].items():
        if hashlib.sha256((Path(folder) / "index.json").read_bytes()).hexdigest() != digest:
            raise ValueError(f"teacher index changed in {folder}")
    init = directory / f"init-{width}.pt"
    dest = directory / f"ffn-{width}"
    if init.exists() or dest.exists():
        raise FileExistsError(f"width {width} already initialized")
    print("Pruning", width, time.ctime(), flush=True)
    sp.run([sys.executable, "src/train/prune_init.py", "--src", H / "hf/Qwen3-0.6B",
            "--vprime-ranking", RANK, "--config", json.dumps({"ffn": width}), "--out", init],
           check=True, env=dict(os.environ, OMP_NUM_THREADS="4"))
    check_host(rc)
    # No periodic scoring against the withdrawn Hermes evaluation set.
    cmd = [sys.executable, "-m", "measure.exec_in_group", rc.root / GROUP_NAME / "tasks",
           "--", "taskset", "-c", "0-5", sys.executable, "src/train/train.py",
           "--init", init, "--loss", "kd", "--out", dest, "--data", base["args"]["data"],
           "--tokens", "96000000", "--batch-seqs", "4", "--grad-accum", "4",
           "--seq-len", "1024", "--lr", "6e-4", "--warmup", "100", "--seed", "0", "--device", "cuda"]
    print("Distilling", width, time.ctime(), flush=True)
    with (directory / f"host-{width}.jsonl").open("x") as log:
        with sp.Popen(cmd, env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")) as proc:
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=30)
                    except sp.TimeoutExpired:
                        # Host-only group telemetry during GPU training, distinct from draft counters.
                        rec = dict(utc=time.time(), pid=proc.pid, swap=swap())
                        try:
                            rec["mbm_bytes"], rec["llc_bytes"] = sample(rc)
                        except ValueError as exc:
                            if "Unavailable" not in str(exc):
                                raise
                            rec["unavailable"] = True
                        print(json.dumps(rec), file=log, flush=True)
                if proc.returncode:
                    raise RuntimeError(f"training exited {proc.returncode} for width {width}")
            finally:
                if proc.poll() is None:
                    proc.terminate()
    print("Completed", width, time.ctime(), flush=True)


if __name__ == "__main__":
    for width in sys.argv[2:]:
        train(Path(sys.argv[1]).resolve(), int(width))
