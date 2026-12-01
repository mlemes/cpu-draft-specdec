"""b11 orchestration CLI: briefs for the editor models, applying their answers, controls.

Run from the repository root with PYTHONPATH=src and the training venv:

  q1-brief  CKPT OUT.txt                    Q1 brief (per-map input statistics) for an editor
  q1-apply  CKPT RESPONSE OUT.pt            parse {"radii": [...]} from an editor answer, refit, save
  q1-rule   CKPT OUT.pt                     radii = p99 of |spline input|, refit, save (kb-grid-rule)
  q1-same   CKPT OUT.pt                     same radii, refit only (kb-refit)
  q2-init   PARENT STATE [--seed S]         new keep-best session (budget 50, caps 1% / 3x RMS)
  q2-brief  STATE OUT.txt                   Q2 brief: tensors, history, answers to queries
  q2-round  STATE RESPONSE                  parse candidates/queries, score candidates, keep best
  q2-random STATE                           10 rounds x 5 random candidates (control)
  q2-final  STATE OUT.pt                    write the best checkpoint
  kd        PARENT OUT.pt --seed S          KD reference on the feedback set (FFN only)

Token sample for Q1: 200k tokens of the b10 data mix, TeacherBatcher seed 1234 (configs/support.py).
Feedback set: /mnt/hdd1/cpu-draft-specdec/b11/feedback-teacher (eval_<domain>.jsonl).
"""
from __future__ import annotations

import argparse
import os
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from support import data_spec  # noqa: E402

from train.data import TeacherBatcher  # noqa: E402
from train.ffn_init import _parse_data_spec  # noqa: E402
from train.student import StudentConfig  # noqa: E402
from train.vprime import vprime_map  # noqa: E402
from wsp import b11, edits, grid, session  # noqa: E402

FEEDBACK = Path("/mnt/hdd1/cpu-draft-specdec/b11/feedback-teacher")
Q1_TOKENS = 200_000
BUDGET = 50
CAPS = edits.Caps(max_frac=0.01, max_rms_mult=3.0)
ROUNDS, PER_ROUND, N_OPS = 10, 5, 4
MAX_RANDOM_ROUNDS = 40  # random control: rounds until BUDGET candidates are scored


def sample_batches(ckpt: dict, tokens: int = Q1_TOKENS) -> list[torch.Tensor]:
    cfg = StudentConfig(**ckpt["config"])
    vmap = vprime_map([int(t) for t in ckpt["vprime"]], cfg.n_vocab_in)
    batcher = TeacherBatcher(_parse_data_spec(data_spec()), vmap, batch_seqs=4, seed=1234)
    out, seen = [], 0
    for b in batcher:
        out.append(b["tokens"])
        seen += b["tokens"].numel()
        if seen >= tokens:
            return out
    return out


Q1_HEADER = """You are editing the weights of a small transformer language model directly, without any training.
Each of its 12 layers has a feed-forward block made of two Kolmogorov-Arnold (KAN) maps: kan1 (512 -> 256)
and kan2 (256 -> 512). Every input feature x of a map passes through cubic B-splines on a uniform grid
covering [-rng, rng] with G = 5 intervals (step h = 2*rng/5); the splines have partial support out to
rng + 3h and are exactly zero beyond it, where only the map's ordinary linear path (silu(x) @ base_weight)
remains. Today every map uses rng = 2.0. The model was trained with this grid, and some maps receive
inputs far outside it.

Your task: choose a grid radius for each of the 24 maps.
- Radius exactly 2.0: that map is left exactly as trained (no change at all).
- Any other radius r: that map's splines are replaced by a least-squares refit, on a sample of real
  inputs, on the new grid [-r, r] (step 2r/5), of a REPAIRED function: inside [-2, 2] the current spline;
  outside it, the spline continued with its value at the nearest grid edge (instead of the current
  fall-off to zero). Beyond the new support (r + 3 * 2r/5) the output is zero again. A larger r repairs
  more of the tail but makes the 5 intervals coarser, so the trained shape inside [-2, 2] is fitted less
  exactly; r < 2 shrinks the grid.
The goal is that the resulting model agrees as often as possible with its teacher model (greedy next-token
agreement on held-out text). Whether the repair helps at all is unknown; keeping maps at 2.0 is legitimate.

Statistics per map (inputs from 200k tokens of training text). Columns: layer, map, current rng, h,
support fractions (full = inside [-rng, rng), partial, zero), quantiles of |x| (p50 p90 p95 p99 p99.9
max), and the RMS of the spline coefficients for each of the 8 basis functions (left to right):

"""

Q1_FOOTER = """
Answer with one JSON object and nothing else: {"radii": [24 positive numbers in the order
layer0.kan1, layer0.kan2, layer1.kan1, ..., layer11.kan2], "rationale": "<at most 80 words>"}
"""


def cmd_q1_brief(a) -> None:
    ckpt = b11.load_ckpt(a.ckpt)
    text = Q1_HEADER + b11.q1_digest(ckpt, sample_batches(ckpt)) + Q1_FOOTER
    Path(a.out).write_text(text)
    print(f"wrote {a.out} ({len(text)} chars)")


def _apply_and_save(ckpt: dict, radii: list[float], out: str, meta: dict, keep_same: bool = True) -> None:
    # keep_same: a map given its current radius stays exactly as trained (no refit).
    new, report = b11.q1_apply(ckpt, radii, sample_batches(ckpt), extend="clamp", keep_same=keep_same)
    new["b11"] = {**meta, "radii": list(radii), "refit_report": report}
    b11.save_ckpt(new, out)
    worst = max(r["rel_err"] for r in report)
    print(f"wrote {out}; max refit rel_err {worst:.3g}")


def cmd_q1_apply(a) -> None:
    ckpt = b11.load_ckpt(a.ckpt)
    text = Path(a.response).read_text()
    radii = b11.parse_radii(text, 2 * StudentConfig(**ckpt["config"]).n_layers)
    _apply_and_save(ckpt, radii, a.out, {"arm": "q1-wsp", "response_file": str(a.response)})


def cmd_q1_rule(a) -> None:
    ckpt = b11.load_ckpt(a.ckpt)
    radii = grid.p99_radii(b11.build_model(ckpt), sample_batches(ckpt))
    _apply_and_save(ckpt, radii, a.out, {"arm": "q1-rule"})


def cmd_q1_same(a) -> None:
    ckpt = b11.load_ckpt(a.ckpt)
    model = b11.build_model(ckpt)
    radii = [m.rng for blk in model.layers for m in (blk.mlp.kan1, blk.mlp.kan2)]
    # kb-refit: the clamped refit at the current radius for every map (the repair without widening).
    _apply_and_save(ckpt, radii, a.out, {"arm": "q1-same"}, keep_same=False)


def cmd_q2_init(a) -> None:
    ckpt = b11.load_ckpt(a.parent)
    session.init(a.state, b11.ffn_tensors(ckpt), BUDGET, CAPS, a.seed)
    meta = {"parent": str(Path(a.parent).resolve()), "seed": a.seed, "queries": []}
    (Path(a.state) / "b11.json").write_text(json.dumps(meta, indent=1))
    print(f"initialised {a.state}")


def _meta(state: str) -> dict:
    return json.loads((Path(state) / "b11.json").read_text())


def _save_meta(state: str, meta: dict) -> None:
    (Path(state) / "b11.json").write_text(json.dumps(meta, indent=1))


def _scorer(state: str):
    ckpt = b11.load_ckpt(_meta(state)["parent"])
    return b11.feedback_scorer(ckpt, FEEDBACK, device="cpu")


Q2_HEADER = """You are editing the feed-forward weights of a small transformer language model directly, without
any training. It is a speculative-decoding draft model: the goal is to raise how often its greedy next
token equals its teacher's, measured on a fixed feedback set of prompts in three domains (English prose
"general", Portuguese financial text "pt_fin", JSON output "json"). The objective is the mean of the three
agreements.

You propose candidate edits; each candidate is applied to the current best weights and scored; if its
objective is strictly higher it becomes the new best. Each scored candidate spends 1 of the budget. The
original weights are scored once for free before your first candidate, so never propose an empty candidate
(empty ones are dropped).
Editable tensors are only the feed-forward ones listed below. An edit is a list of ops:
  {"op": "scale", "tensor": NAME, "rows": [a, b] or null, "cols": [c, d] or null, "factor": F}
  {"op": "add",   "tensor": NAME, "rows": ..., "cols": ..., "value": V}
  {"op": "set",   "tensor": NAME, "index": [[i, j], ...], "values": [...]}   (at most 1000 entries)
  {"op": "reset", "tensor": NAME, "rows": ..., "cols": ...}                 (back to the original)
Ranges are half-open row/column index ranges; null means all. Caps, measured against the ORIGINAL weights:
at most 1% of all feed-forward coordinates may differ, and no coordinate may move by more than 3x the RMS
of its tensor. A candidate that breaks a cap is rejected without spending budget.
You may also ask to see tensor slices (at most 2000 numbers per round) with
  "queries": [{"tensor": NAME, "rows": [a, b], "cols": [c, d]}]; the answers come in the next round.
"""

Q2_FOOTER = """
Answer with one JSON object and nothing else:
{"candidates": [[op, ...], ...] (1 to 5 candidates, applied in order), "queries": [...] (optional),
 "notes": "<at most 60 words: what you are testing>"}
"""


def cmd_q2_brief(a) -> None:
    st = session.status(a.state)
    meta = _meta(a.state)
    best = session.best(a.state)
    parent = b11.ffn_tensors(b11.load_ckpt(meta["parent"]))
    lines = [Q2_HEADER, f"Budget left: {st['budget_left']} of {BUDGET}. "
             f"Best objective so far: {st['best_objective']} (scores {st['best_scores']}).\n",
             "History (most recent last):"]
    for i, rec in enumerate(st["history"]):
        if rec["status"] == "scored":
            lines.append(f"  #{i}: objective {rec['objective']:.4f} scores "
                         f"{ {k: round(v, 4) for k, v in rec['scores'].items()} } improved={rec['improved']}"
                         f" changed_frac={rec['report']['changed_frac']:.2e}")
        else:
            lines.append(f"  #{i}: {rec['status']} {rec.get('error', '')[:120]}")
    for i, notes in enumerate(meta.get("notes", [])):
        lines.append(f"  your notes, round {i}: {notes[:200]}")
    lines.append("\nTensors (name shape rms mean min max | rms of change vs original, fraction changed):")
    lines.append(b11.tensor_digest(best, parent))
    if meta.get("queries"):
        lines.append("\nAnswers to your queries (current best weights):")
        lines.append(b11.answer_queries(best, meta["queries"]))
    lines.append(Q2_FOOTER)
    text = "\n".join(lines)
    Path(a.out).write_text(text)
    print(f"wrote {a.out} ({len(text)} chars)")


def cmd_q2_round(a) -> None:
    text = Path(a.response).read_text()
    candidates, queries = b11.parse_q2(text)
    # An empty candidate would re-score the current best; the original is scored for free,
    # so empty candidates are dropped without spending budget (recorded in b11.json).
    n_empty = sum(1 for c in candidates if not c)
    candidates = [c for c in candidates if c]
    try:
        notes = str(b11.parse_json_response(text).get("notes", ""))
    except ValueError:
        notes = ""
    recs = session.propose(a.state, candidates, _scorer(a.state))
    meta = _meta(a.state)
    meta["queries"] = queries
    meta.setdefault("notes", []).append(notes)
    meta.setdefault("responses", []).append(str(Path(a.response).resolve()))
    meta.setdefault("dropped_empty", []).append(n_empty)
    _save_meta(a.state, meta)
    st = session.status(a.state)
    print(json.dumps({"results": [{k: r.get(k) for k in ("status", "objective", "improved")} for r in recs],
                      "budget_left": st["budget_left"], "best": st["best_objective"]}))


def cmd_q2_random(a) -> None:
    """Random edits until the budget is spent (rejected candidates cost nothing, as for the editor, so they are
    replaced). Resumable: the generator is replayed past every candidate already in the session's history."""
    rng = random.Random(_meta(a.state)["seed"])
    parent = b11.ffn_tensors(b11.load_ckpt(_meta(a.state)["parent"]))
    scorer = _scorer(a.state)
    for _ in range(len(session.status(a.state)["history"])):
        edits.random_ops(parent, rng, N_OPS, CAPS)
    for r in range(MAX_RANDOM_ROUNDS):
        st = session.status(a.state)
        if st["budget_left"] == 0:
            break
        cands = [edits.random_ops(parent, rng, N_OPS, CAPS) for _ in range(PER_ROUND)]
        session.propose(a.state, cands, scorer)
        st = session.status(a.state)
        print(f"round {r}: budget_left {st['budget_left']} best {st['best_objective']}", flush=True)


def cmd_q2_final(a) -> None:
    meta = _meta(a.state)
    ckpt = b11.load_ckpt(meta["parent"])
    st = session.status(a.state)
    out = b11.with_ffn(ckpt, session.best(a.state))
    out["b11"] = {"state": str(Path(a.state).resolve()), "seed": meta["seed"], "budget_used": BUDGET - st["budget_left"],
                  "best_objective": st["best_objective"], "best_scores": st["best_scores"]}
    b11.save_ckpt(out, a.out)
    print(f"wrote {a.out}")


def cmd_kd(a) -> None:
    ckpt = b11.load_ckpt(a.parent)
    out = b11.kd_reference(ckpt, FEEDBACK, a.seed, steps=BUDGET, batch=6, lr=1e-4, device="cpu")
    b11.save_ckpt(out, a.out)
    print(f"wrote {a.out}")


def main() -> int:
    torch.set_num_threads(int(os.environ.get("B11_THREADS", "4")))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, args in [("q1-brief", ["ckpt", "out"]), ("q1-apply", ["ckpt", "response", "out"]),
                       ("q1-rule", ["ckpt", "out"]), ("q1-same", ["ckpt", "out"]),
                       ("q2-init", ["parent", "state"]), ("q2-brief", ["state", "out"]),
                       ("q2-round", ["state", "response"]), ("q2-random", ["state"]),
                       ("q2-final", ["state", "out"]), ("kd", ["parent", "out"])]:
        p = sub.add_parser(name)
        for arg in args:
            p.add_argument(arg)
        if name in ("q2-init", "kd"):
            p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"q1-brief": cmd_q1_brief, "q1-apply": cmd_q1_apply, "q1-rule": cmd_q1_rule, "q1-same": cmd_q1_same,
     "q2-init": cmd_q2_init, "q2-brief": cmd_q2_brief, "q2-round": cmd_q2_round, "q2-random": cmd_q2_random,
     "q2-final": cmd_q2_final, "kd": cmd_kd}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
