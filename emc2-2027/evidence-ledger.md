# Evidence ledger for the EMC² development paper

## Current paper

[V] The December 18 revision uses the [360-prompt study](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md) and [acquisition protocol](../experiments/stage-b-distillation/b5-cache-behavior/followup.md#completed-results-and-export-map). The validation set is separate. Each live comparison uses the same 360 final prompts across 12 workloads and five repeats, with one first call per condition and repeat excluded. The specialist and block-length studies have separate target-only journals. The [run index](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/run-index.json) pins binaries, models, input digests, manifests and revisions. The [plan](../docs/XP-plan.md) covers training, active byte estimates, measurement settings and coverage thresholds.

| Paper location | Evidence and interpretation |
|---|---|
| Abstract, Table 1 and conclusion | [Specialist summary](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/live.json), keys `target`, `shared`, `balanced`, `original`, `shuffled`. Means and p95 are rounded local milliseconds. Divide mean target time by mean condition time before rounding. The direct shared-to-balanced ratio is `shared_over_balanced_ci`. |
| Training and Table 2 | [Six-way assignment](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/coverage.json), [extension exposure](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/training.json), [validation probes](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/probes.json), [routing](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/routing.json) and [live results](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/live.json). Top-1 is 100 times `top1`. Used counts nonzero `routes_first_repeat` entries. The shared control is reused for both training methods. A dagger marks `diagnostic_only`. |
| Expert comparisons | [Gains over sharing](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/interaction.json) and [joint minus independent](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/joint.json) in validation percentage points. At 24 Q8 experts, the direct time comparison uses `joint-q8-k24.independent_over_joint_ci` in the routing file. |
| Abstract, Table 3 and conclusion | [Block results](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/blocks.json). Use `target`, `g2`, `g4` and `g6` with the new target mean of 1,944.8 ms. Acceptance is accepted over proposed tokens. Exact requires identical IDs and termination in all five repeats. The `g2_over_g4_ci` and `g6_over_g4_ci` fields compare durations, with four guesses in the denominator. |
| Table 4 and JSON tail latency | [Workloads](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/workloads.csv), study `length`, and `by_domain` in the block results. Ratios use 150 warm calls each. Exact counts use the 30 distinct prompts per workload at two guesses. Six-guess JSON p95 is 1,850 ms against 1,286 ms for GPU only. |
| Timing sensitivity | [Repeat means](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/repeats.csv) include paired target ratios omitting index 2. In each live summary, `clean_requests` excludes sets flagged in any condition of that comparison. Divide the corresponding target `clean_ms` by each draft `clean_ms`. `matched_only_ratio` uses prompts with exact output across repeats. |
| Cache and counters | [A0 check](../experiments/stage-a-feasibility/a0-counter-validation/results/a0-20261121T004958Z/summary.json) and [probe results](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/probes.json) compare decode group traffic at 14 versus four ways on 36 matched prompts. [Block counters](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/block-counters.json) instead cover full requests including prefill. Missing counter pairs remain in the time analysis. |

[V] Intervals are stored as estimate, lower and upper bounds. The [report code](../experiments/stage-b-distillation/b5-cache-behavior/configs/followup_run.py) groups the five repeats by prompt before [paired resampling](../src/measure/stats.py). All 45,000 warm live observations and 49,500 CPU probe observations belong to development runs. [U] Independent sealed verification, first publication dates of every passage and semantic quality remain unresolved.

## Earlier fixed-prefix study · progressive-20261216

[V] The current paper uses the 1.73× shared prefix ratio, incomplete target JSON and shared first-disagreement replay only in its limitations section. Table numbers below refer to the [earlier draft](https://github.com/mlemes/cpu-draft-specdec/blob/e4220cba2840eefd3d4f835b9e9196eff764643d/emc2-2027/preview/paper.pdf).

[V] The [development run](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/notes.md) finished December 17 at 02:38:28 UTC. Paths below use the [export directory](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/) unless stated otherwise. The [protocol](../experiments/stage-b-distillation/b5-cache-behavior/progressive.md) defines the experiment. `95ffedf` identifies the checkout with local changes at acquisition. Use artifact hashes to identify the actual files.

| Paper claim | Evidence and scope |
|---|---|
| Data, hardware and weights | [Manifest](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/manifest.json) and [source index](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/sources.json). The 2025 training pool spans May 1 to December 31. Validation and test come from separate 2026 records. The [builder](../src/data/progressive.py) and [labeler](../experiments/stage-b-distillation/b5-cache-behavior/configs/label_sweep.py) enforce the material and completion checks. |
| Tables 1 and 2 | [Screens](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/screens.json) and [stage selections](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/selection.json). Teacher-forced mean top-1 over 60 prompts at 14 ways. Q8_0, 1M positions, K=6 and six adapted FFNs advanced. The matched K=1 control is distinct from the highest-scoring K=1, 12-FFN screen. |
| Layout and traffic | The base GGUF hash starts `425c6ffb9fd1`, the specialist bank `a9d40986dd94` and the matched control `6b26c178b84b`. [E] Touched bytes assume one embedding row. [V] MBM ratios compare matched prompts at 14 and four ways in CPU-only validation. [U] They do not establish full residency during live verification. |
| Abstract, Tables 3–4 and conclusion | [Metrics](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/metrics.jsonl), [summary](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/summary.json) and [paired audit](audit_sweep.py). Five repeats of 60 test prompts per condition. Mean client times 882.6, 510.5, 515.1 and 519.2 ms respectively for target, shared, clustered and shuffled. Speedup divides target time by arm time. |
| Interruptions | 316 first warm rows following worker restarts and two shuffled swap flags. Removing complete sets touched by either flag leaves 100 matched sets and 50 IDs. The 1.72× results are descriptive sensitivity checks. Recovery and failed-attempt costs are excluded. |
| Prefix limits | The target responses in local `progressive-20261216/labels/test/rows.jsonl` stop mid-fixture on all five Python records and mid-object on all five JSON records. The [audit](audit_sweep.py) verifies identical shared and routed outputs and recomputes the 50-prompt and 45-prompt sensitivity checks. |
| First disagreements | [Top two logits and IDs](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/first-differences.json) and [method](../experiments/stage-b-distillation/b5-cache-behavior/followup.md). Replayed the first warm repeat for each original disagreement. The final batch reproduced the live choice on 5/10 shared, 4/10 routed and 4/11 shuffled. No later training or latency results enter the paper. |
| Table 5 | Separate HTTP development acquisition below. The earlier Hermes results remain withdrawn. |

[V] Recompute the final summary using `python3 -I emc2-2027/audit_sweep.py`. The audit compares SHA-256 digests of complete ID sequences, groups repeats by prompt and reproduces the paired client intervals. The local originals under `runs/progressive-20261216/` include `screen-*/metrics.jsonl`, `final/metrics.jsonl`, `final/manifest.json` and `controller.log`. The export preserves aggregate validation evidence and digest references. It excludes full responses, model files, logs and checkpoints.

## Earlier HTTP study

### Split audit

[V] Historical teacher input `corpora/train/json.jsonl` contains 91 of the 100 A4 prompts with their reference answers, including 19 of the first 20. Source paths below are relative to `/mnt/hdd1/cpu-draft-specdec/` unless linked. The SHA-256 chain connects [A4 prompts](../experiments/stage-a-feasibility/a4-reference-draft/configs/prompts_json.jsonl) to the overlap audit and the original student to its training input.

| Artifact | Digest prefix |
|---|---|
| A4 Hermes prompt file | 43d0ff01cea2 |
| Historical JSON training input | c1f544963cdc |
| `teacher/json/d98cdcbd03e1/index.json` | 08753e5b34c5 |
| `runs/b2/kd-pruned-json23-20261122T041545Z/manifest.json` | 0318b67cec12 |
| `runs/emc2-20261215/corrected-train/json.jsonl` | 5797acbb6e34 |

[V] [Prompt selection](../src/data/prepare_prompts.py) draws two prose workloads before its Hermes shuffle. The old training builder reset the random generator. The [corrected builder](../src/data/build_train_corpus.py) now checks the A4 manifest and removes rows by normalized user turn. The rebuilt file has 1,141 documents and zero A4 user matches. Other rebuilt domain hashes are unchanged. The original weights were retained. No student trained on the corrected data is claimed here.

[V] Historical Hermes speed and agreement claims and the mixed C1 counts have been retired. No estimate of the effect of leakage can be identified from a cross-dataset difference.

### Development acquisition

[V] Run `dev-emc2-20261215T162239Z` uses project HEAD `95ffedfdf35394fc3ee0d737b8281f991e9c52ca` plus local changes. The [run manifest](../experiments/stage-c-end-to-end/c1-correctness/results/dev-emc2-20261215T162239Z/manifest.json) pins runner, model, patch, server and prompt digests. The launched driver is saved as `runs/dev-emc2-20261215T162239Z/driver.py`. A subsequent change to the manifest finalizer persists end-of-run metadata and checksums in the copied manifest dictionary. No request or sampler logic changed.

- [Prompt builder](../src/data/emc2_prompts.py) and `runs/emc2-20261215/prompts/prompts_manifest.json` (SHA-256 prefix c504850ecbb5). Each of six sets has 100 rows. Inputs use the first-generation A4 English and Portuguese prompts, [JSON Mode Verifiable](https://huggingface.co/datasets/interstellarninja/json-mode-verifiable/tree/e09f03a0afcfd4c6b4edcc855d9e635a06341d79), [HumanEval](https://github.com/openai/human-eval), [GSM8K](https://github.com/openai/grade-school-math) and [Project Gutenberg 11](https://www.gutenberg.org/ebooks/11). The three added source files and hashes are pinned by the builder. Download date 2026-12-15. Code is treated as text and never executed.
- [Runner](../src/measure/emc2_run.py), [pairing](../src/measure/greedy_pairs.py) and [analysis](../src/measure/emc2_analysis.py). [Per-request records](../experiments/stage-c-end-to-end/c1-correctness/results/dev-emc2-20261215T162239Z/metrics.jsonl) exclude response content. Full responses, generated IDs, server logs and the original driver remain in `runs/dev-emc2-20261215T162239Z/`. [Paired summary](../experiments/stage-c-end-to-end/c1-correctness/results/dev-emc2-20261215T162239Z/summary.json) includes separate cold and warm sections.
- The order begins with target only, CPU2, CPU6, CPU4, GPU4, lookup4. Each repeat rotates this order one step. Each arm receives one separate buffer-pressure probe in each domain, two warm-ups, then a common seeded shuffle of all 600 prompts. The primary quantities are rates computed with the native first-token convention, time ratios and exact returned-string matches. Prompt identities are paired within repeat, domain and state. Ratios above one favor the draft. The bootstrap uses [paired resampling](../src/measure/stats.py), after taking within-ID means across five repeats. Neither the five observations per prompt nor windows from the same article constitute independent new prompts.
- [V] SMT was enabled. The process affinity mask covered CPU IDs 0–5. Background clients, including the desktop, remained on the GPU. [U] The runtime working set after repacking and L3 residency remain unmeasured. GGUF tensor sizes are layout estimates only. A client duration includes the local HTTP exchange with token IDs requested, without streaming. It excludes server loading. No semantic or schema-validity evaluation was performed.

### Reproduce on the research host

Use fresh output directories. The prompt preparation command requires the three digest-pinned public files from `SOURCES` under `corpora/emc2-public-20261215/` and the existing research corpora. The development runner is deliberately tied to the frozen model hashes. The original split audit requires retaining the original JSON input and teacher indexes.

```sh
H=/mnt/hdd1/cpu-draft-specdec
P="$H/venv-train/bin/python"
OUT="$H/runs/emc2-$(date -u +%Y%m%dT%H%M%SZ)"
"$P" -I src/data/build_train_corpus.py --corpora "$H/corpora" --out "$OUT/corrected-train"
"$P" -I src/data/emc2_prompts.py "$OUT/prompts"
"$P" -I src/measure/emc2_run.py "$OUT/prompts"
# Use the new results directory printed by the runner.
"$P" -I src/measure/emc2_analysis.py "$RESULTS"
```

[U] The C1 stochastic and matched-prefix verification tests, isolated replications and operator-sealed reevaluation remain open. The [registered B11 evaluator](../.ml-referee.toml) does not certify any of the above. The [publication rule](../docs/proposal.md#design-change-2026-11-27-second-evaluation-pass-under-ml-referee-planned) still applies.
