# Architecture

[V] December 18, 2026. The [completed specialist and length studies](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md) cover 360 final prompts. See the [latest protocol](#sequential-drafting-and-block-length--december-18-2026). The earlier [60-prompt sweep](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/notes.md) uses a sequential local worker. The original research design below also describes planned components.

## Measured configuration in the 60-prompt sweep

[V] The [live worker](../experiments/stage-b-distillation/b5-cache-behavior/configs/live_sweep.cpp) uses a CPU Q8_0 student (hidden 512, FFN 1,536) and CUDA Qwen3-8B Q4_K_M. A TF-IDF centroid chooses one of six suffixes for the request. The [bank](../experiments/stage-b-distillation/b5-cache-behavior/configs/specialist_bank.h) copies six layers of quantized gate, up and down projections into existing slots when the route changes. A shared control uses the same slots and a single suffix. Drafting precedes verification. No overlap or per-token routing is used in this comparison.

[V] The earlier [request-level diagram](assets/request-moe.svg) illustrates the twelve-specialist pilot. The following component list also covers proposed architectures.

## Components

| Component | Location | Role |
|---|---|---|
| Target runtime | `third_party/llama.cpp`, CUDA backend | Runs Qwen3-8B Q4_K_M on the RTX 3070 for decode, block verification and teacher scoring |
| Draft runtime | `third_party/llama.cpp`, CPU backend | Runs the student on the Ryzen CPU with AVX2 kernels; MoE layers use `mul_mat_id`, which skips unrouted experts |
| Draft-head patch | `src/patches/llama.cpp-vprime.patch` | Built (Qwen3 only). Optional tensor `output_vmap.weight` (I32, n_vocab): the draft computes logits for V′ only and the graph expands them to the full vocabulary with -inf outside V′ (`ggml_fill` pad row, `ggml_concat`, `ggml_get_rows`). Map values are not range-checked at load; the exporter guarantees them, so only exporter-produced GGUFs are supported |
| Speculative loop | `src/specdec/` | One process holding both models: drafts γ tokens on the CPU, verifies on the GPU (greedy or stochastic), rolls back both KV caches, logs per-round timings |
| Measurement | `src/measure/` | resctrl (CAT masks, MBM, occupancy), `perf` core and uncore events, IBS sampling, manifest writer, touched-byte calculator from tensor layouts and routing traces |
| Teacher scorer | `src/teacher/teacher_score` (C++, libllama) | Built. Packs corpus text into fixed-length sequences, runs the deployed target and stores per-position top-32 log-probabilities (spec: `docs/specs/stage-b-tooling.md` §2) |
| Training | `src/train/` | Built: V′ selection, Qwen3-layout student, pruned initialization from Qwen3-0.6B, teacher batcher, KD/CE/TV losses, trainer and offline-acceptance evaluator, FFN types (swiglu, mlp, mlp_rational, gr_kan, bspline_kan) and train.ffn_init for b10 (§3). Planned: MoE upcycling, sticky-routing penalty |
| Model building | `src/models/` | Built: GGUF I/O, random-weight GGUFs for latency sweeps, and student GGUF exporter with V′ head (`export_student_gguf.py`). Quantize with the patched `llama-quantize` (`output_vmap.weight` stays I32) (pruning lives in `src/train/prune_init.py`) |

## Development probe for EMC² (2026-12-15)

[V] `src/data/emc2_prompts.py` verifies the frozen student's training inputs, screens the six development workloads and hashes the selected prompts. `src/measure/emc2_run.py` uses the A4 server command and HTTP client for matched greedy requests. `src/measure/greedy_pairs.py` joins on workload, prompt ID, repeat and cold/warm state. The target-only response is the reference. String matches, emitted ID matches and timing differences are separate observations. This is a C1 development probe, separate from the sealed B11 evaluator.

## Pinned runtime

- llama.cpp commit `29b52d398b294509746ec0a3f28948a3107c0213`, cloned into `third_party/llama.cpp` on 2026-11-20.
- Build: `cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=ON -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF`, then `cmake --build build -j 10 --target llama-bench llama-cli llama-server llama-speculative llama-speculative-simple llama-lookup llama-perplexity llama-quantize`. CUDA 12.4 does not support gcc 15, so gcc 13 is the CUDA host compiler.
- `src/patches/llama.cpp-vprime.patch` is applied on top of the pinned commit (`git apply` in `third_party/llama.cpp`, then rebuild). Development clone: `../llama-cpp-vprime`, branch `vprime`.
- Changing the commit or flags is a recorded design change.

## Experiment b11: weight-space programming and sealed scoring (added 2026-12-01)

- `src/wsp/grid.py`: spline support fractions, per-map p99 radii, and least-squares refit of spline coefficients onto a new grid (`StudentConfig.kan_ranges`).
- `src/wsp/edits.py` and `session.py`: a capped edit language (scale, add, set and reset on FFN tensor slices; at most 1% of coordinates changed, each by at most 3× the tensor RMS) and a keep-best loop with a scoring budget, persisted in a state directory.
- `src/wsp/b11.py`: editor briefs, parsing of editor answers, the feedback scorer (CPU float32 `eval_alpha.evaluate`) and the KD reference.
- Editors are LLMs run through the delegation server in text-only mode (explorer role, no tools needed): they receive a brief and return JSON. The orchestrator applies, scores and returns results in the next brief. Their sandboxes cannot see `$HDD` or the ml-referee store [V, 2026-12-01, all three editor harnesses].
- `src/referee/`: `evaluator.py` (sealed by ml-referee; registry of 26 contrasts), `predict.py` (the predict command; checks its own sha256, CPU float32 teacher forcing as in `eval_alpha`), `codec.py` and `build_pool_table.py`.

## Placement

- GPU: target weights (about 5 GB), target KV cache (147 KB per token), verification and, optionally, the stochastic acceptance kernel.
- CPU L3 (goal): the draft's touched weights per token (about 56 MB at Q8_0) and, when it fits, the draft's KV cache (6 KB per token).
- RAM: everything the draft stores but does not touch for the current token: unrouted experts, the full input-embedding table, and teacher-data buffers.

## PCIe traffic per round

| Mode | CPU → GPU | GPU → CPU |
|---|---|---|
| Greedy | γ draft token IDs | Accepted count and the correction or bonus token |
| Stochastic, CPU-side acceptance | γ draft token IDs | Target logits for γ + 1 positions (about 3 MB at γ = 4) |
| Stochastic, GPU-side acceptance | Draft token IDs and q̃ over V′ (about 256 KB at γ = 4) | Accepted count and sampled token |

## Invariants

- Target file, quantization and sampler chain are fixed across compared runs.
- Draft and target share token IDs. V′ only restricts what the draft can propose.
- After every round both KV caches hold exactly the committed prefix.

## B5 depth and precision probe

[V] The [B5 controller](../experiments/stage-b-distillation/b5-cache-behavior/depth.md) uses `measure.exec_in_group` to place a CPU-only llama.cpp worker in an operator-provisioned CAT group before any threads start. The controller reads MBM and LLC occupancy outside the worker at prefill and decode boundaries. Missing counters, overlapping masks or unexpected group membership invalidate the run.

[V] The [width comparison](../experiments/stage-b-distillation/b5-cache-behavior/width.md) uses the same B5 worker and counters. Two 12-layer SwiGLU checkpoints retain 2,560 or 3,072 neurons per layer. The controller measures each format alongside L12 and L18 in the same sweep.

## Request-level specialization

[V] The [request-level specialization pilot](../experiments/stage-b-distillation/b5-cache-behavior/specialists.md) fits a TF-IDF router on training prompts. It chooses one Q8_0 SwiGLU block for the final layer of a shared pruned Qwen3-0.6B draft. The CPU probe has one writable slot. The bank stays in host memory. A change of route copies three matrices into that slot after clearing the prior request's KV state. Prefill includes the copy. The selector runs offline, so its latency is excluded.

[V] The [progressive sweep](../experiments/stage-b-distillation/b5-cache-behavior/progressive.md) adds variable-depth quantized FFN banks, a domain-trained prompt classifier and an in-process sequential GPU verifier. The CPU and target caches roll back to the committed prefix after rejected guesses.

[V] The progressive controller holds a single-writer lock. Its stages use request journals and atomic checkpoints to resume after an interruption. The operator restores the benchmark environment before [relaunching the service](../experiments/stage-b-distillation/b5-cache-behavior/progressive.md#power-loss-recovery).

[V] The resctrl reader distinguishes the kernel's `Unavailable` signal from other invalid readings. The progressive controller owns [worker retries](../experiments/stage-b-distillation/b5-cache-behavior/progressive.md#missing-counter-readings) for that signal.

### B5 follow-up · 2026-12-17

[V] The direct worker returns IDs before detokenization. The controller samples group counters outside the local request timer. A separate teacher-forced probe owns CAT contrasts. Matched-prefix replay rebuilds target history and records top-two logits. The training allocator balances answer positions while keeping the original inference centroids. [Protocol and artifact paths](../experiments/stage-b-distillation/b5-cache-behavior/followup.md).

[V] The [expert-count extension](../experiments/stage-b-distillation/b5-cache-behavior/followup.md#additional-expert-counts--december-17-2026) adds balanced banks of 12, 18 and 24 specialists. The controller waits on the same hardware lock, reuses the existing CPU probe and live worker, and loads one six-layer suffix per request.

[V] Each bank carries its base GGUF path, expected tensor byte count and prompt router. The new live worker uses the same direct timing boundaries for Q4_K_M and Q8_0. Matched independent counts share a router. Joint banks learn separate routers. The single active FFN suffix occupies six layers.

[V] The joint trainer samples one expert, updates the six active FFNs on target labels and updates a linear router on the selected experts’ costs. Inactive training states live in host memory. The exported CPU router consumes only prompt features and uses deterministic argmax. [Updated XP plan](XP-plan.md).

### Sequential drafting and block length · December 18, 2026

[V] The [completed comparison](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md) uses a 12-layer Qwen3-0.6B derivative with 512 hidden units and a 32,768-ID head. Q8_0 uses 1,536-wide FFNs and Q4_K_M uses 3,072. One prompt selects one suffix for the final six FFNs. Shared, independent and joint banks use the same sequential CPU loop. The learned router makes one deterministic choice at inference. The independent banks alone share their routing assignments across widths.

[V] The [block runner](https://github.com/mlemes/cpu-draft-specdec/blob/1bf1ce81d24eeab7b586027f7ef6345e470ae016/experiments/stage-b-distillation/b5-cache-behavior/configs/block_sweep.py) sends the worker a maximum of 2, 4 or 6 guesses with the shared Q8 weights, or zero for the GPU alone. The worker checks the limit and echoes it. The CPU proposes sequentially, then the GPU verifies the block. The engines roll back rejected history. The controller records ID receipt before reading text or sampling counters. The desktop lock serializes acquisitions.

[V] The traffic screen passed for all 25 CPU configurations. The longest run can touch more input rows than the original five-row estimate covers. [U] CAT capacity and group counters cannot establish continuous weight residency.
