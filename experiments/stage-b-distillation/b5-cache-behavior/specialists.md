# One learned specialist per request

> [V] Historical development experiment. The [completed progressive sweep](results/progressive-20261216/notes.md) compares the selected bank and a matched shared control in live generation. The [subsequent 360-prompt comparison](results/followup-20261217/notes.md) covers Q8 and Q4 specialists and a separate shared-Q8 block-length test. The protocols and prompts differ.

[V] Development pilot on 2026-12-16. [Results](results/specialists-20261216T160743Z/notes.md) · [Record provenance](results/specialists-20261216T160743Z/sources.json) · [Run manifest](results/specialists-20261216T160743Z/manifest.json)

## What changes

[V] All arms use 12 workloads and the same shared draft. K = 1, 3, 6, 12 and 24 is the number of alternative final-layer feed-forward blocks. K = 1 continues training on every example and controls for the extra optimization. Each larger bank partitions those same updates across K independent copies. K changes total storage and training examples per block. The per-token active dimensions stay fixed.

[V] A [word TF-IDF router](../../../src/train/prompt_router.py) fits spherical k-means on the 120 rendered training prompts using seed 1234. It takes one nearest-centroid decision from the prompt before generation. Domain labels and answers are excluded from its input. The CPU replay uses these frozen assignments. It includes the block switch in prefill timing and excludes the offline routing computation. There is no per-token rerouting.

[V] The [training script](configs/train_specialists.py) initializes the 12-layer, hidden-512, FFN-1536 student by pruning Qwen3-0.6B. The output head keeps the observed training IDs and two special IDs, then fills to 32,768 by increasing token ID. Qwen3-8B Q4_K_M supplies up to 64 greedy tokens per prompt with thinking disabled. Cross-entropy scores those tokens only. Shared training takes 12 passes of 30 four-example steps at 0.0003. Each bank gets two more passes of 120 single-example steps across its blocks at 0.00015, with a fresh AdamW optimizer per block. The shared layers and head are frozen during these passes. The 7,125 unique training positions by sequence index are reused across epochs. [U] This small fit does not estimate performance after large-scale distillation.

## Data boundaries

[V] Both splits use observations, dated mission reports, decisions or filings after the [Qwen3 release on April 29, 2025](https://qwenlm.github.io/blog/qwen3/). Each of the following tasks has 10 training records from 2025 and five development records from 2026. The first observed record date is June 5, 2025, by the end date for market windows. The earliest market observation is June 2, 2025. [Source URLs, evidence, material hashes and 23 snapshot hashes](results/specialists-20261216T160743Z/sources.json) identify the exact records.

| Workloads | Underlying evidence [V] |
|---|---|
| Two-turn chat, instruction following, summarization, QA, EN to Brazilian PT translation | Separate [NASA station dispatches](https://www.nasa.gov/blogs/spacestation/2025/09/) with dated mission activity. Chat has a fixed acknowledgment before the follow-up. |
| Python, arithmetic, JSON | Separate [USGS observed events](https://earthquake.usgs.gov/fdsnws/event/1/) with UTC origin times and event IDs. Math uses distinct fractional depths. |
| Finance EN, PT | Four trading days per example from US Treasury 2- and 10-year yields or BCB PTAX bid and ask observations. |
| Law EN, PT | Dated [US Supreme Court dispositions](https://www.supremecourt.gov/opinions/slipopinion/24) and new Brazilian Câmara bill filings. A filing establishes the proposal and its date. It does not establish enactment. |

[V] The field `published` is the date of the source event, decision, filing, report or last market observation. It supplies a lower bound on when the specific record could have been available. [U] Exact first online timestamps and private model corpora are unknown. The temporal claim covers those new events and records. It does not extend to cited laws, common methods or task wording. These are custom analogues of benchmark task types.

[V] [Split validation](../../../src/data/fresh_guard.py) checks dates, distinct IDs, disjoint source URLs and groups, normalized prompt/material equality, held-out content inside training examples and material five-word shingle Jaccard at least 0.70. Generic introductions originally produced identical normalized completions for 12 evaluation rows. The first fit stopped. Prompts for four tasks were revised, then repeated round-depth calculations were excluded. Unchanged responses were reused only when generation settings, target, server and full source row matched. Final validation includes teacher responses. Separate processes produced each split. [U] Shared templates and paraphrases can remain. The screening changes used development responses, so evaluation is unsealed. A new sealed pass is required for publication.

## Training distribution

[V] Each workload supplies 10 training prompts (8.33%) and five evaluation prompts. The token shares below count supervised output positions before repetition. The training loss ignores prompt positions. At K = 12, each workload maps to a different route in both splits. Reused task templates make this separation easier.

| Workload | Training prompt tokens | Training answer tokens | Answer share | Evaluation answer tokens | K = 12 route |
|---|---:|---:|---:|---:|---:|
| chat | 1,477 | 494 | 6.93% | 230 | 0 |
| finance_en | 1,830 | 640 | 8.98% | 320 | 4 |
| finance_pt | 1,903 | 640 | 8.98% | 320 | 1 |
| instruction | 1,056 | 453 | 6.36% | 224 | 9 |
| json | 1,155 | 640 | 8.98% | 320 | 3 |
| law_en | 1,392 | 640 | 8.98% | 320 | 2 |
| law_pt | 1,513 | 640 | 8.98% | 320 | 6 |
| math | 1,341 | 640 | 8.98% | 320 | 8 |
| python | 1,220 | 640 | 8.98% | 320 | 7 |
| qa | 1,075 | 640 | 8.98% | 320 | 5 |
| summary | 1,002 | 425 | 5.96% | 198 | 11 |
| translation | 994 | 633 | 8.88% | 300 | 10 |
| **Total** | **15,958** | **7,125** | **100%** | **3,512** | |

## Cache interpretation

[V] The CPU probe uses one writable slot for the three Q8_0 matrices of layer 11, with CPU repacking disabled. Each trained block is 2,506,752 bytes. The runtime also holds the K source blocks in RAM and 139,587,072 bytes of model tensors including the slot and full input table. [E] One input row, the lookup table and active tensors total 56,934,432 bytes per token, or 56,936,608 bytes over five distinct input rows. This already includes the selected specialist. [V] The worker allocates 12 MiB KV storage at capacity 2,048, a 0.58 MiB output buffer and a 792.53 MiB compute buffer. Allocated sizes do not measure touched bytes.

[V] The [A0 check](../../stage-a-feasibility/a0-counter-validation/results/a0-20261121T004958Z/summary.json) passed. On six pinned physical cores the worker samples group MBM traffic and LLC occupancy before prefill, after prefill and after decode. The 14-way allocation covers all 60 prompts. Four ways cover one matched prompt per workload. Five repeats shuffle prompt and arm order. Each load has a separate first request without flushing the filesystem cache. The first next-token prediction comes from prefill. Timing per decode token uses the remaining positions. The group counters include KV, temporary storage and runtime accesses. They cannot identify individual weight lines or guarantee residency.

## Reproduction

[V] Follow the [operator setup](depth.md#operator-setup). From the repository root, use a new HDD directory and the preserved snapshots. The commands below regenerate every response. The recorded run also retained prior versions under `withdrawn/` and `repeated-depth/` for the cached rows. Keep those directories for provenance only.

```bash
set -euo pipefail
H=/mnt/hdd1/cpu-draft-specdec
P=$H/venv-train/bin/python
B=experiments/stage-b-distillation/b5-cache-behavior
C=$B/configs
F=$H/runs/fresh12-$(date -u +%Y%m%dT%H%M%SZ)
mkdir "$F"
cp -r "$H/runs/fresh12-20261216/raw" "$F/"
export PYTHONPATH=$PWD/src:$PWD/third_party/llama.cpp/gguf-py:$PWD/$C
"$P" -m data.fresh12 "$F"
"$P" "$C/fresh_teacher.py" "$F"
OMP_NUM_THREADS=6 "$P" "$C/train_specialists.py" "$F"
L=third_party/llama.cpp; g++ -DSPECIALISTS -std=c++17 -Wall -Wextra -Werror -O2 -I"$L/src" -I"$L/include" -I"$L/ggml/include" -I"$L/vendor" "$C/draft_probe.cpp" -L"$L/build/bin" -Wl,-rpath,"$PWD/$L/build/bin" -lllama -lggml -lggml-base -o "$F/specialist_probe"
"$P" "$C/run_specialists.py" "$F" | tee "$F/probe.log"
"$P" "$C/summarize_specialists.py" "$(head -1 "$F/probe.log")"
```
