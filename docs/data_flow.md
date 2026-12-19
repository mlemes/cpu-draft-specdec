# Data flow

[V] December 18, 2026. The [completed specialist and length studies](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md) cover 360 final prompts. See the [latest protocol](#completed-b5-exports--december-18-2026). The earlier [60-prompt sweep](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/notes.md) uses a sequential local worker. The original research design below also describes planned components.

Large artifacts live under `/mnt/hdd1/cpu-draft-specdec/` (abbreviated `$HDD` below). Only small results and manifests are committed.

## Pipeline

1. **Corpora** (public only): general text, Portuguese financial text, structured JSON tasks. Raw files in `$HDD/corpora/<name>/`, with a manifest listing source URL, license, download date and SHA-256.
2. **Training text** (`src/data/build_train_corpus.py`). [V] From 2026-12-15, JSON rows are excluded by normalized user text from the actual A4 prompt file and its digest is recorded. Use a new output directory. The historical `$HDD/corpora/train/json.jsonl` overlaps 91 A4 prompts, and its trained checkpoints remain historical. A corrected corpus alone does not update teacher shards or weights. Use distinct paths for regenerated shards and verify the input hashes before training.
3. **Vocabulary subset V′.** a5 ranks token IDs by frequency in domain text (`experiments/stage-a-feasibility/a5-vocab-coverage/results/<run>/ranking.json`); `src/train/vprime.py` takes the first 32,768 and forces the two Qwen3 end tokens in.
4. **Teacher scoring** (`src/teacher/teacher_score`, experiment b1): sequences of 1024 tokens; per position top-32 token IDs (uint32) and fp16 log-probabilities over the full vocabulary (tail mass = 1 − Σ p). 196 B per token, in `$HDD/teacher/<domain>/<target_sha12>/` with `index.json`.
4b. **Offline-acceptance evaluation set** (`src/data/gen_eval_set.py`): target greedy continuations of the a4 prompts with per-position top-32 log-probabilities, `$HDD/eval/<target_sha12>/eval_<domain>.jsonl`.
5. **On-policy data.** The student generates continuations, then the teacher scores them as in step 4.
6. **Training** (experiments b2–b4, `src/train/train.py`). Run directories `$HDD/runs/b2/<run_id>/` with `metrics.jsonl`, checkpoints (`config`, float32 `state_dict`, `vprime`) and `manifest.json`; small summaries are copied to `experiments/stage-b-distillation/<exp>/results/<run_id>/`. For b10 the per-arm init checkpoints are written by `train.ffn_init` to `$HDD/runs/b10/init/<arm>.pt` (`<arm>-s<seed>.pt` for seeds other than 0) and the training runs to `$HDD/runs/b10/<run_id>/`. `configs/analyze.py` scores checkpoints named `arm` or `arm@s<k>`, reports paired differences per seed and pooled over seeds, and with `--cache-dir` keeps per-prompt scores in `<sha256 key>.npz` (key: checkpoint, eval files, limit, device) (spec: `docs/specs/b10-ffn-variants.md`).
6b. **Weight-space programming and sealed scoring (b11, added 2026-12-01).**
    - Sealed pool: `src/data/build_sealed_pool.py --mode sealed` writes fresh prompts to `$HDD/referee/pool-prompts/` (general: WikiText-103 test windows outside every a4 prompt span; pt_fin and json prompts are built too, but only general is scored). `gen_eval_set.py --domains general` writes `$HDD/referee/pool-teacher/eval_general.jsonl`, and `src/referee/build_pool_table.py` writes `$HDD/referee/pool.parquet` (columns prompt_id, domain, prompt_tokens, gen_input = generated tokens, gen_tokens = teacher top-1 ids, the label). The operator seals it with `ml-referee seal --evaluator src/referee/evaluator.py` (`.ml-referee.toml`); the sealed copy lives in the ml-referee store under `~/.local/share/ml-referee/<project id>/`.
    - Feedback set: `build_sealed_pool.py --mode feedback` (training-distribution prompts, deduplicated against a4 and the pool) to `$HDD/b11/feedback-prompts/`, and teacher continuations to `$HDD/b11/feedback-teacher/`.
    - Editing: `experiments/stage-b-distillation/b11-kan-wsp/configs/b11.py` writes editor briefs, applies editor answers (`src/wsp/b11.py`, `grid.py`, `edits.py`, `session.py`) and keeps session state under `$HDD/b11/q1/` and `$HDD/b11/q2/<arm>-s<k>/` (`state.json`, `parent.pt`, `best.pt`, `b11.json`). Final checkpoints: `$HDD/b11/ckpt/<arm>@<run>.pt`.
    - Sealed scoring: `ml-referee eval --predict-cmd "<venv python> src/referee/predict.py --features {features} --out {out} --contrast <id> --ckpts <manifest> --self-sha <sha256>"` for each registered contrast. The ledger records one value per contrast.
7. **Export** (`src/models/export_student_gguf.py`). Student `.pt` checkpoint to Qwen3 GGUF with `output_vmap.weight` and copied tokenizer keys, then quantization. Output: `$HDD/gguf/<student>/<run_id>-<quant>.gguf` with its SHA-256 recorded in the run manifest.
8. **Benchmarks and end-to-end runs** (Stages A–D). Per run: `experiments/<stage>/<exp>/results/<run_id>/manifest.json` and `metrics.jsonl` in the repository; raw logs, counter dumps and routing traces in `$HDD/runs/<run_id>/`.
9. **Online adaptation** (Stage D). Target distributions captured during verification go to `$HDD/teacher/online/<stream>/` in the format of step 4 and feed step 6.

## EMC² development data (2026-12-15)

[V] Public additions live under `$HDD/corpora/emc2-public-20261215/`. The original checkpoint stays fixed. `$HDD/runs/emc2-20261215/prompts/` contains the six screened prompt files and their manifest. An exact normalized substring check covers each continuation prompt or user turn against each teacher source. [U] Paraphrase overlap and upstream model exposure. The corrected training inputs are in `$HDD/runs/emc2-20261215/corrected-train/`.

The C1 probe writes manifests and per-request metrics under `experiments/stage-c-end-to-end/c1-correctness/results/dev-emc2-*/`. Raw responses, including text, IDs and timings, and per-arm logs stay under `$HDD/runs/<run_id>/`. Reuse the same prompt, repeat and cache-pressure condition for all comparisons. Keep operator-sealed data separate from development prompts.

## Retention

- Teacher data and GGUF files are kept for as long as the project runs, because results must be reproducible from them.
- Random-weight GGUFs used for latency sweeps can be regenerated from their seed and configuration and may be deleted.

## B5 depth and precision probe

[V] The [preparation step](../experiments/stage-b-distillation/b5-cache-behavior/depth.md) exports B5 and B6 checkpoints to FP16, then each final format independently. The inventory and screened reference traces live in `$HDD/runs/depth-quant-20261216T0217Z/`. The controller writes `manifest.json`, `metrics.jsonl` and on completion `summary.json` under `experiments/stage-b-distillation/b5-cache-behavior/results/<run_id>/`. Logs and predicted IDs go to `$HDD/runs/<run_id>/`. Inventory bytes are estimates of the active footprint. Only monitored runs can support cache claims.

[V] For the [B5 width comparison](../experiments/stage-b-distillation/b5-cache-behavior/width.md), `configs/train_width.py` uses the B5 manifest and seven teacher indexes to train new pruned checkpoints on the GPU. `configs/prepare_width.py` combines their three exports each with six prior control files and copies the screened traces and worker. The controller writes `width-<UTC>` results with per-request swap snapshots. Training logs, checkpoints and host samples stay under `$HDD/runs/width-quant-20261216T1258Z/`.

## Fresh development workloads

[V] The [request-level specialization pilot](../experiments/stage-b-distillation/b5-cache-behavior/specialists.md) uses `$HDD/runs/fresh12-20261216/`. Dated public snapshots in `raw/` feed `data.fresh12`. Separate target processes generate `labels/train.jsonl` and `labels/evaluation.jsonl`. The split guard screens generated responses too. Only training rows supply vocabulary IDs, optimizer targets and router features. The CPU replay reads evaluation prompts and target traces after fitting. Keep `fit/`, input snapshots, provenance, target traces and raw predictions together. Earlier generation directories provide cached unchanged rows only. Exclude their superseded prompts and the stopped training attempt.

[V] The [progressive sweep](../experiments/stage-b-distillation/b5-cache-behavior/progressive.md) uses dated public snapshots, disjoint 2025 training and 2026 validation and final records, and nested label files. Validation controls advancement. Final greedy traces remain separate from the ranking. Raw data and checkpoints stay on the HDD.

[V] The [published development export](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/notes.md) keeps the final run manifest with shortened paths and reduced GPU metadata, 22 validation summaries, selection decisions, 47 source snapshot references and 1,220 final observations. Each output is represented by its length and the SHA-256 digest of its compact JSON token array. Run `python3 -I emc2-2027/audit_sweep.py` for the warm paired comparisons. Twenty first requests are separate. The metrics exclude discarded attempts, and `after_restart` marks the first retained measurement after a journal resume.

[V] During the [progressive sweep](../experiments/stage-b-distillation/b5-cache-behavior/progressive.md#power-loss-recovery), per-request journals are the source for evaluation metrics. During training, `resume.pt` identifies committed metrics, packed specialists and the next batch. The controller removes the checkpoint after publishing `complete.json`.

[V] The progressive sweep journals only requests with all counter samples present. A transient missing reading triggers [bounded retries](../experiments/stage-b-distillation/b5-cache-behavior/progressive.md#missing-counter-readings) from the last committed offset.

### B5 follow-up · 2026-12-17

[V] Frozen training rows and excluded prior records feed the split guard. New 2026 records yield 360 validation and 360 final prompts. The training allocator writes routes and a separate bank. Validation target traces feed the CPU probe. After cache eligibility, live journals feed the answer exposure check, per-prompt agreement audit and paired summary. Old acquired files remain read-only inputs. [Protocol and artifact paths](../experiments/stage-b-distillation/b5-cache-behavior/followup.md).

[V] The [expert-count extension](../experiments/stage-b-distillation/b5-cache-behavior/followup.md#additional-expert-counts--december-17-2026) adds balanced banks of 12, 18 and 24 specialists. The original manifests and target journals supply the input digests and paired prompt order. Separate training, probe and live journals under `expert-counts/` feed a combined report without editing the parent results.

[V] Independent profiles consume identical training assignments per count. The separate cache journals feed paired per-prompt gains over each shared baseline in `expert-counts/cache/agreement_contrasts.json`. The combined live report checks identical routing between profiles before comparing timings.

[V] Training-only centroid scores feed the joint router. The selected suffix returns per-request loss for the router update. Saved route histories, optimizer states and router weights support restart. Cache and live comparisons pair joint and independent banks by profile, count, prompt and repeat. [Updated XP plan](XP-plan.md).

### Completed B5 exports · December 18, 2026

[V] The parent produced five four-guess live conditions, including the target. The extension replayed its prompt order and paired 16 additional arms with the parent target. The combined [live summary](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/live.json) applies the swap and restart filter across all 21 arms. The [training exposure](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/training.json) and [route counts](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/routing.json) preserve zero-use experts. Coverage failures stay visible as diagnostics.

[V] The block acquisition verified the parent test digest and shared weights. It wrote an independent target and three draft journals per repeat under `block-lengths/`. Resume checks prompt order and the maximum guess count. Five sets of paired warm rows fed the [length summary](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/blocks.json). A missing counter boundary excludes only the counter pair. Target-only measurements never cross between the two live analyses.

[V] [Source mapping](../experiments/stage-b-distillation/b5-cache-behavior/followup.md#completed-results-and-export-map) · [Run fingerprints](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/run-index.json). The repository exports aggregates. Local journals retain unaggregated IDs, termination, replies and counter samples.
