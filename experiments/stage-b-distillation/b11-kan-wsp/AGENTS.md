# b11: weight-space programming on the b10 KAN and gated-block drafts (plan)

Status: **draft plan, 2026-11-30, revised after review (gpt-6.2-astra), not started.** Not yet recorded in `docs/proposal.md`; once approved, add a dated design-change note there (rule 9) and update `docs/architecture.md` and `docs/data_flow.md`. Builds on b10 (`../b10-kan-ffn/AGENTS.md`, `docs/article-kan.md`).

## Background

Weight-space programming (WSP): a general LLM reads and writes a network's weights directly, without an optimizer, often with a loop of up to about 50 forward-pass evaluations (Takehi, Teoh, Zhang, Khattab, MIT, Nov 2026, https://rikiyat.github.io/blog/weight-space-programming/) [R]. Evidence relevant to this project:

- Targeted edits work on fixable defects: editing 0.016% of Qwen3.5-0.8B's weights (two MLP down projections) raised MATH-500 from 7.9% to 48.1%, mostly by stopping runaway loops; a Gemma 3 270M control did not move (Takehi et al.) [R].
- WSP did not improve networks that were already well trained (Varam et al., arXiv 2611.13758) [R]. Written networks behave like sparse programs and lose to plain Python on rule tasks (56% against 97–100%, Lehmann, arXiv 2611.16981) [R].
- Warm starts do not survive gradients: in Lehmann, PPO's first update destroyed the written weights [R]. In b10, the KAN fitted to the trained FFN led `ds-fresh` by about 0.12 on English at 4M tokens and trailed by 0.011 at 96M [V, `docs/article-kan.md` section 8].
- No WSP work on KANs, splines or rational activations was found, and none cites KAN 2.0's kanpiler (arXiv 2408.10205) [R; literature search 2026-11-30, not exhaustive]. A metanetwork over KAN weights exists (WS-KAN, arXiv 2602.16316) [R].

Expected outcome [E]: WSP will not raise the general-prose agreement of a trained draft. Its plausible uses are fixing defects that can be diagnosed by inspection (b10's spline input range) and cheap per-domain refresh (stage D). A negative result is reported as such.

**Correction to b10 found in review.** `bspline_basis` places knots at `(idx - order) * h - rng` (`src/train/student.py:230`). With G = 5, k = 3 and rng = 2, the bases are non-zero out to ±4.4, not ±2. The b10 statement that inputs outside [−2, 2] use "only the block's ordinary weight path" (`docs/article-kan.md` section 9) therefore overstates the inactive fraction. Step 0 measures the true zero-support fraction (|x| ≥ 4.4) and the partial-support fraction (2 ≤ |x| < 4.4) per layer and per map, and the article gets a correction note.

## Questions

Each question has its own gate; none vetoes another.

- **Q1, range repair (KAN-specific, no feedback).** Does an LLM that inspects spline weights and input statistics choose per-map grid radii that beat both the unchanged model and the rule-based 99th-percentile radius (`docs/article-kan.md` section 10)?
- **Q2, edit under feedback.** With the same budget of feedback evaluations, editable tensors, edit-size cap and selection rule, does an LLM editor raise agreement more than random-search editing? Run on `kan-bspline` and on `ds-cont`. KD fine-tuning on the same prompts is reported alongside as a reference, at its measured cost and with its extra supervision disclosed.
- **Q3, persistence (only for a question that passes).** Does the gain survive 4M further KD tokens, compared with the unedited parent continued on identical tokens and schedule?

## Model change required for Q1

`KANLinear` stores one `rng` from `StudentConfig.kan_range` for every layer (`src/train/student.py:269`), so tensor writes cannot persist a per-map radius. Add an optional per-map radius list to the config (default: absent, so the current behaviour and old checkpoints are unchanged), keep `state_dict` names and the `vprime` entry, and test reload parity (identical logits for an old checkpoint). Shapes, parameter counts and touched bytes are unchanged; `spline_weight` keeps G + k = 8 coefficients per edge, with `base_weight` separate. A GGUF path would need the radii as metadata, but none is built unless a gate passes.

## Arms

Each arm changes one thing from its parent. Touched weight bytes per token at Q8_0 stay within 1% of D-S (`../b10-kan-ffn/configs/budget.py`); values change, shapes never.

| Arm | Parent | Change |
|---|---|---|
| `kb-ref` | `kan-bspline` final (b10) | none, rescored |
| `kb-refit` | `kb-ref` | same radius 2.0, common least-squares refit (measures refit loss alone) |
| `kb-grid-rule` | `kb-ref` | per-map radius = p99 of \|spline input\|, then the common refit |
| `kb-grid-wsp-<e>` | `kb-ref` | per-map radius chosen by editor `<e>` from weights and input statistics, then the common refit |
| `kb-edit-wsp-sol` | `kb-ref` | edit loop by `sol` under the Q2 budget |
| `kb-edit-rand` | `kb-ref` | random edits under the identical budget |
| `kb-edit-kd` | `kb-ref` | KD on the feedback prompts (reference only) |
| `ds-ref2` | `ds-cont` final (b10) | none, rescored |
| `ds-edit-wsp-sol`, `ds-edit-rand`, `ds-edit-kd` | `ds-ref2` | as the `kb-edit-*` arms |

`<e>` in `kb-grid-wsp-<e>` is `sol`, `neon` or `opus` (Method 3); the editor is the only difference between those three arms. Every other WSP arm uses `sol` only.

**Common refit, revised 2026-12-01.** The first version fitted each spline to its own trained output, which is exactly zero beyond the old support. Every radius then reproduces the same function, so no radius could change agreement; two of the first five `sol` answers pointed this out by keeping radius 2.0. Those five answers are discarded, and every Q1 arm uses the revised target (`grid.refit_radii(..., extend="clamp")`): the old spline evaluated at x clipped to the old grid [−2, 2), which continues each spline with its edge value instead of letting it fall to zero. The radius decides how far this repaired function is represented, and it stays the only variable between `kb-refit`, `kb-grid-rule` and `kb-grid-wsp-<e>`.

**Original common refit (superseded).** For each input j of each KAN map, fit new coefficients by least squares to the frozen old spline output φ_j(x) on a fixed 4M-token sample of that input, with the new knots; `base_weight` is unchanged. Rule and WSP arms differ only in the radii fed to it.

**Q2 budget, identical for WSP and random.** 50 `score()` calls; editable tensors = FFN weights of all layers; at most 1% of FFN coordinates changed in total, each by at most 3× that tensor's RMS [E: caps chosen to bound the search, not tuned]; keep the best checkpoint by mean feedback agreement over the three domains. Random proposals: Gaussian perturbation of a random coordinate subset at the cap.

## Method

1. **Feedback set.** 50 prompts per domain drawn from the training distribution (see "ml-referee design"), checked for duplicates against the a4 prompts, the b10 development sets and the sealed pool, and scored with `src/data/gen_eval_set.py`.
2. **Editor harness** (new, `src/wsp/`). It exposes only `list_tensors()`, `read(name, slice)`, `stats(name)`, `input_stats(layer)`, `write(name, slice, values)` (which enforces the caps) and `score()`. `score()` returns only the three per-domain aggregate agreements. The editor's sandbox gets an allowlist: the harness, the parent checkpoint and the feedback scorer, nothing else from the repository or `/mnt/hdd1`. The harness logs every write, so the changed fraction, bytes changed per tensor and the edit history are reproducible.
3. **Editor models** (user choice, 2026-11-30). `sol` runs every WSP step. `neon` and `opus` run Q1 only, to compare editors on one step at low cost. Each runs through `delegate` with the same brief, harness and budget:

   | `<e>` | Model | Harness (quota) | Effort |
   |---|---|---|---|
   | `sol` | `gpt-6.2-sol` (latest Sol in `models`) | codex | high |
   | `neon` | `gemini-4-neon-high` | agy | high |
   | `opus` | `claude-opus-5-5` | claude (Claude Code) | high |

   All three differ from the plan reviewer (`gpt-6.2-astra`). Sessions are capped at 600 s, so a 50-call loop runs as chained sessions on the same model, resuming from saved state. Whether this fits is [U] until step 0.
4. **Repeats.** 5 independent runs (seeds 0–4) for every WSP arm per editor and for every random and KD arm (project rule 4). Parents, `kb-refit` and `kb-grid-rule` are deterministic.
5. **Scoring.** CPU float32 `src/train/eval_alpha.py` on the b10 development sets (100 prompts per domain). Extend `../b10-kan-ffn/configs/analyze.py` with b11 contrasts against a fixed parent (its seed pairing at `analyze.py:128` assumes both arms have seeds). Report two intervals per contrast: prompt-level (paired bootstrap, 2000 draws) and run-level (t interval over the 5 runs).
6. **Decision rule, prespecified.** Primary metric: general English agreement on the sealed pool. Primary contrasts (four, `sol` only): `kb-grid-wsp-sol` − `kb-grid-rule`, `kb-grid-wsp-sol` − `kb-ref`, `kb-edit-wsp-sol` − `kb-edit-rand`, `ds-edit-wsp-sol` − `ds-edit-rand`. Bonferroni adjustment across the four (α/4). A contrast passes if its adjusted run-level lower bound is above zero. Q1 passes only if both Q1 contrasts pass. Editor comparison, a separate family (Holm over two, descriptive, decides nothing): `kb-grid-wsp-neon` − `kb-grid-wsp-sol` and `kb-grid-wsp-opus` − `kb-grid-wsp-sol` on agreement, plus the chosen radii (distance from the p99 rule, spread over the 5 runs). pt_fin, json and all KD comparisons are descriptive. WSP counts as not inferior to KD if the lower bound of `edit-wsp` − `edit-kd` is above −0.005 [E: about the smallest b10 effect].
7. **Integrity: ml-referee from the start.** Before step 1, the ml-referee setup of `docs/proposal.md` (design change 2026-11-27) is done: `.ml-referee.toml`, an evaluator that wraps `eval_alpha.py`, fresh held-out prompts, and the operator runs `ml-referee seal`. The b11 feedback set is deduplicated against the sealed set. Every b11 arm, and every b10 checkpoint behind a reported claim, is scored through `ml-referee eval`; the operator runs the final `ml-referee claim`. Development-set scores (item 5) are kept for continuity with b10 and labelled as development results. ml-referee hooks are a policy layer, not a sandbox, and whether they fire inside delegation workers is [U]; the editor allowlist (item 2) is the primary barrier. The editor's own reports are never results.

## ml-referee design (added 2026-11-30)

ml-referee v0.1 seals a table, hides its label column from a predict command, runs a sealed evaluator on the predictions and records one `value` per evaluation in a hash-chained ledger, under a fixed evaluation budget (`src/ml_referee/runner.py`, `seal.py`). The mapping:

- **Sealed pool** (`src/data/build_sealed_pool.py`). general: 300 WikiText-103 test windows whose prompt span does not overlap any a4 prompt span. pt_fin: every Copom window from meetings 262–283 that does not overlap an a4 prompt span (about 120–140 [E]: the held-out meetings hold about 55k words). json: a fresh public source not derived from hermes-function-calling-v1, if one exists; otherwise json is reported from the development set only. All training json rows come from Hermes, so no unused Hermes row exists. Teacher continuations come from `gen_eval_set.py` (128 tokens, same target and settings). One row per prompt: `prompt_id`, `domain`, `prompt_tokens`, `gen_input` (the teacher continuation, needed for teacher forcing) and the label `gen_tokens` (the same continuation).
- **Known limit.** Teacher-forced agreement needs the teacher continuation as input, so the predictor necessarily sees the label tokens. ml-referee certifies that the prompts were sealed before scoring, that the evaluator and the list of contrasts were fixed, the evaluation budget and the ledger. It does not certify the predictor's honesty. The predictor (`src/referee/predict.py`) is committed, and the predict command passes its sha256 so that the ledger's `predict_cmd_sha256` binds the script's content. The script checks its own hash at start.
- **Predictions.** One string column per row: `<contrast_id>|<arm>@<run>=<argmax ids>;...`, covering every checkpoint the contrast needs.
- **Evaluator** (`src/referee/evaluator.py`, sealed). It holds the registry of contrasts below and rejects any other contrast or a wrong set of arms or runs. `value` is the decision statistic on general English, position-weighted: the lower bound of a t interval at level 1 − α/m over runs (paired by seed, or against a fixed parent) or a Welch interval (WSP against random), or, for descriptive contrasts, the mean difference.
- **Registry and budget.**
  - Retest (row 26, b10 rule unchanged: per arm, both lower bounds above zero at 95%, seed-paired). Arms `kan-bspline-n1`, `kan-bspline-fit-n1`, `kan-bspline-n1-p99`, `kan-bspline-fit-n1-p99`, `gr-kan-n1` and `mlp-rational-n1`, each against `ds-fresh-n1` and against `mlp-silu-n1`: 12 contrasts.
  - b11 primary: the 4 contrasts of Method 6, with Bonferroni α/4. Holm is replaced by Bonferroni because each evaluation returns one number.
  - Descriptive: 2 editor contrasts, 2 KD contrasts, 4 b10 claims (`ds-cont` − `ds-fresh`, `kan-bspline` − `ds-fresh`, `kan-bspline-fit` − `ds-fresh`, `gr-kan-n1` − `mlp-silu-n1`), and up to 2 Q3 contrasts.
  - `holdout.budget` = 30 (28 registered, 1 claim reserve, 1 spare). `eval.predict_timeout_s` = 7200.
- **Feedback set.** It is drawn from the training distribution (WikiText-103 train, Copom 232–261, the training rows of Hermes json-mode-singleturn), not from the pool, so the pool is sealed whole (`holdout.fraction` 0.99). The KD reference arms use the same feedback set.

## Implementation notes (2026-12-01)

- **Editors run in text-only mode.** The delegation sandboxes have no torch and cannot see `$HDD`, so an editor cannot call the harness itself. Each editor session gets a brief (`configs/b11.py q1-brief` / `q2-brief`) and returns JSON. The orchestrator applies it (`q1-apply` / `q2-round`), scores it on the feedback set, and puts the results and any requested tensor slices into the next brief. Role: explorer, with tools unused. Q2 runs 10 rounds of up to 5 candidates (the 50 `score()` calls), applied in order to the current best. The random control uses the same rounds, with 4 random ops per candidate.
- **Isolation [V, 2026-12-01].** In the `gpt-6.2-sol` and `gemini-4-neon-high` sandboxes, `$HDD/referee`, `$HDD/eval`, `$HDD/b11`, `$HDD/hidden-tests` and `~/.local/share/ml-referee` do not exist. The `claude-opus-5-5` harness refuses any path outside its worktree.
- **Sealed pool, general English only.** It holds 300 fresh WikiText-103 test windows (at most 1.6% of 8-grams shared with any a4 prompt). pt_fin cannot be sealed fresh: the held-out Copom minutes repeat paragraphs from meeting to meeting (median 36% of 8-grams shared with the a4 prompts), so pt_fin stays a development-set result. JSON has a fresh source (`interstellarninja/json-mode-verifiable` rev e09f03a0, Apache-2.0, deduplicated against every Hermes file), but the registry decides on general English only, so json also stays a development-set result.
- **Pool label.** The label is the teacher's top-1 id per position, as `eval_alpha` scores, and the generated tokens are the teacher-forcing input. Positions lost to `max_seq` truncation are excluded.
- **Scoring conditions.** Feedback scoring, the KD reference and the predictor all run on the CPU in float32. KD reference: 50 Adam steps, 6 feedback rows per step, lr 1e-4, FFN tensors only.

## Cost [E]

- Editor tokens: a KAN map is too large to read whole (`spline_weight` of the first map is 256 × 512·8 ≈ 1.05M numbers), so the editor works from `stats` and slices. Token cost per run is [U] until step 0.
- Compute: refits take minutes; each `score()` is one 150-prompt pass [U]; KD references take under 1 h on the GPU each.

## Steps

0. Smoke test and measurements: per-map support fractions (zero, partial, full) on `kb-ref`; reload parity of the per-map radius change; one `sol` session with 3 `score()` calls, recording time, tokens and cap enforcement; one Q1 session each for `neon` and `opus`. Stop if the allowlist cannot isolate the editor.
1. Q1: `kb-refit`, `kb-grid-rule`, `kb-grid-wsp-{sol,neon,opus}`.
2. Q2 on `kb-ref`, then on `ds-ref2`.
3. Q3 for any question that passed: winner and parent continued on identical 4M tokens, seeds and schedule.

**Run count.** 4 deterministic (`kb-ref`, `kb-refit`, `kb-grid-rule`, `ds-ref2`); 25 editor runs (`sol` 15, `neon` 5, `opus` 5); 10 random; 10 KD; Q3 conditional. Total 49 before Q3.

**Stop if** neither Q1 nor Q2 passes. Then write the negative result, with the support correction, into `docs/article-kan.md`, and build no runtime path.

## Outputs

`results/<run_id>/manifest.json` (project rule, plus editor model, budget used, changed fraction, caps, edit log hash), `metrics.jsonl`, edit logs under `/mnt/hdd1/cpu-draft-specdec/runs/b11/`.
