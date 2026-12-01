"""b11 development-set analysis: the registered contrasts on the b10 development prompts (all domains).

Scores every checkpoint on $HDD/eval/<tag>/eval_<domain>.jsonl on the CPU in float32 (b10 analyze.py
per_prompt, cached by content hash) and reports, for each contrast of src/referee/evaluator.py and each
domain: the mean difference, a prompt-level 95% CI (paired bootstrap over prompts, 2000 draws, seed 0,
pooled over runs), and a run-level t interval at the contrast's alpha (paired, fixed-parent or Welch, as the
sealed evaluator computes it). These are development results; the decision is the sealed evaluation.

Usage: PYTHONPATH=src python analyze_dev.py --manifest CKPTS.json --out OUT.json [--contrasts id,id,...]
CKPTS.json maps "<arm>@<run>" to checkpoint paths.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import mpmath

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EVAL_DIR = Path("/mnt/hdd1/cpu-draft-specdec/eval/d98cdcbd03e1")
CACHE = Path("/mnt/hdd1/cpu-draft-specdec/b11/score-cache")
DOMAINS = ("general", "pt_fin", "json")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b10 = _load("b10_analyze", REPO / "experiments/stage-b-distillation/b10-kan-ffn/configs/analyze.py")
try:
    import scipy.stats  # noqa: F401
except ModuleNotFoundError:  # venv-train has no scipy; only REGISTRY is used from the evaluator
    import sys
    import types
    _st = types.ModuleType("scipy.stats")
    _st.t = None
    sys.modules["scipy"] = types.ModuleType("scipy")
    sys.modules["scipy.stats"] = _st
evaluator = _load("referee_evaluator", REPO / "src/referee/evaluator.py")


def scores_for(name: str, ckpt: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    import torch

    from train.student import Student, StudentConfig

    dev = torch.device("cpu")
    key = b10.score_key(ckpt, EVAL_DIR, None, "cpu")
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"{key}.npz"
    if cache.is_file():
        z = np.load(cache)
        return {d: (z[f"{d}_agree"], z[f"{d}_count"]) for d in DOMAINS}
    obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = Student(StudentConfig(**obj["config"]))
    model.load_state_dict(obj["state_dict"])
    model.float().eval()
    out = {d: b10.per_prompt(model, [int(t) for t in obj["vprime"]], EVAL_DIR / f"eval_{d}.jsonl", dev, None)
           for d in DOMAINS}
    tmp = cache.with_suffix(".tmp.npz")  # write then rename: a crash must not leave a truncated cache entry
    np.savez(tmp, **{f"{d}_agree": a for d, (a, c) in out.items()}, **{f"{d}_count": c for d, (a, c) in out.items()})
    tmp.replace(cache)
    print(f"scored {name}", flush=True)
    return out


def t_ppf(q: float, nu: float) -> float:
    """Student-t quantile for q > 0.5 (mpmath; venv-train has no scipy)."""
    def sf(t):
        return 0.5 * mpmath.betainc(nu / 2, 0.5, 0, nu / (nu + t * t), regularized=True)
    lo, hi = 0.0, 1.0
    while sf(hi) > 1 - q:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sf(mid) > 1 - q else (lo, mid)
    return (lo + hi) / 2


def t_lower(d: list[float], alpha: float) -> float:
    k = len(d)
    if k < 2:
        return float("nan")
    return float(np.mean(d) - t_ppf(1 - alpha / 2, k - 1) * np.std(d, ddof=1) / math.sqrt(k))


def welch_lower(a: list[float], b: list[float], alpha: float) -> float:
    n1, n2 = len(a), len(b)
    v1, v2 = np.var(a, ddof=1) / n1, np.var(b, ddof=1) / n2
    se = math.sqrt(v1 + v2)
    if se == 0:
        return float(np.mean(a) - np.mean(b))
    nu = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    return float(np.mean(a) - np.mean(b) - t_ppf(1 - alpha / 2, nu) * se)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--contrasts", default=None)
    a = ap.parse_args()
    import torch

    torch.set_num_threads(4)
    manifest = json.loads(Path(a.manifest).read_text())
    reg = evaluator.REGISTRY
    wanted = a.contrasts.split(",") if a.contrasts else list(reg)
    scores = {}
    out = {"eval_dir": str(EVAL_DIR), "contrasts": []}
    rng = np.random.default_rng(0)
    for cid in wanted:
        spec = reg[cid]
        keys = evaluator_keys(spec)
        if not all(k in manifest for k in keys):
            continue
        for k in keys:
            if k not in scores:
                scores[k] = scores_for(k, Path(manifest[k]))
        for d in DOMAINS:
            rate = {k: scores[k][d][0].sum() / scores[k][d][1].sum() for k in keys}
            w = scores[keys[0]][d][1]
            boot_idx = rng.integers(0, len(w), size=(2000, len(w)))
            row = {"contrast": cid, "domain": d, "type": spec_type(spec)}
            cand_keys, ref_keys = split_keys(spec)
            if row["type"] == "welch":
                da = [rate[k] for k in cand_keys]
                db = [rate[k] for k in ref_keys]
                row["delta"] = float(np.mean(da) - np.mean(db))
                row["run_lower"] = welch_lower(da, db, spec_alpha(spec))
                diff = (np.mean([scores[k][d][0] for k in cand_keys], 0) - np.mean([scores[k][d][0] for k in ref_keys], 0))
            else:
                pairs = list(zip(cand_keys, ref_keys))
                dd = [rate[c] - rate[r] for c, r in pairs]
                row["delta"] = float(np.mean(dd))
                row["run_deltas"] = [float(x) for x in dd]
                row["run_lower"] = t_lower(dd, spec_alpha(spec)) if len(dd) > 1 else None
                diff = np.mean([scores[c][d][0] - scores[r][d][0] for c, r in pairs], 0)
            boot = diff[boot_idx].sum(1) / w[boot_idx].sum(1)
            row["prompt_ci95"] = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
            out["contrasts"].append(row)
            print(json.dumps({k: row[k] for k in ("contrast", "domain", "delta", "run_lower", "prompt_ci95") if k in row}))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


def spec_type(spec) -> str:
    return str(spec["kind"])


def spec_alpha(spec) -> float:
    return float(spec["alpha"]) if spec.get("alpha") is not None else 0.05


def split_keys(spec) -> tuple[list[str], list[str]]:
    cand, ref = spec["cand"], spec["ref"]
    cr, rr = list(spec["cand_runs"]), list(spec["ref_runs"])
    t = spec_type(spec)
    if t == "paired_seed":
        return [f"{cand}@{r}" for r in cr], [f"{ref}@{r}" for r in rr]
    if t == "fixed_parent":
        return [f"{cand}@{r}" for r in cr], [f"{ref}@{rr[0]}" for _ in cr]
    if t == "welch":
        return [f"{cand}@{r}" for r in cr], [f"{ref}@{r}" for r in rr]
    return [f"{cand}@{cr[0]}"], [f"{ref}@{rr[0]}"]


def evaluator_keys(spec) -> list[str]:
    c, r = split_keys(spec)
    return sorted(set(c) | set(r))


if __name__ == "__main__":
    raise SystemExit(main())
