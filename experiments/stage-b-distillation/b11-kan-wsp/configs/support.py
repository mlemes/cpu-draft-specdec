"""Row 2 of the b11 plan: true B-spline support fractions of trained KAN checkpoints.

Usage: PYTHONPATH=src python support.py --tokens 500000 --out results/support.json CKPT [CKPT ...]
Token sample: the b10 data mix, TeacherBatcher seed 1234 (not the training order), 4 x 1024 per batch.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch

from train.data import TeacherBatcher
from train.ffn_init import _parse_data_spec
from train.student import Student, StudentConfig
from train.vprime import vprime_map
from wsp.grid import support_fractions

HDD = Path("/mnt/hdd1/cpu-draft-specdec")


def data_spec() -> str:
    tag = subprocess.run(["sha256sum", str(HDD / "gguf/Qwen3-8B-Q4_K_M.gguf")], capture_output=True,
                         text=True, check=True).stdout[:12]
    t = HDD / "teacher"
    mix = {"general": 0.135, "general2": 0.225, "pt_general": 0.135, "pt_general2": 0.225,
           "pt_fin": 0.05, "json": 0.08, "json_extra": 0.15}
    return ",".join(f"{t}/{d}/{tag}:{w}" for d, w in mix.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--tokens", type=int, default=500_000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    spec = _parse_data_spec(data_spec())
    out = {"tokens": args.tokens, "batcher_seed": 1234, "data": data_spec(), "ckpts": {}}
    for path in args.ckpts:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = StudentConfig(**ckpt["config"])
        model = Student(cfg)
        model.load_state_dict(ckpt["state_dict"])
        vmap = vprime_map([int(t) for t in ckpt["vprime"]], cfg.n_vocab_in)
        batcher = TeacherBatcher(spec, vmap, batch_seqs=4, seed=1234)

        def batches():
            seen = 0
            for b in batcher:
                yield b["tokens"]
                seen += b["tokens"].numel()
                if seen >= args.tokens:
                    return

        out["ckpts"][path] = support_fractions(model, batches())
        print(path, [(r["layer"], r["map"], round(r["full"], 3), round(r["zero"], 4)) for r in out["ckpts"][path]][-4:])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
