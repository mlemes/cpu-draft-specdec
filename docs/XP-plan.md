# XP plan · CPU speculative decoding with independent and joint expert training

**Completed development study · December 17–18, 2026 · Ryzen 5 5500X3D and RTX 3070**

[V] [All conditions and results](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md) · [Per-workload measurements](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/workloads.csv). The specialist comparison completed 37,800 warm requests and 49,500 CPU probes. The separate length comparison added 7,200 warm requests. Both used the same 360 final prompts. No speculative condition passed exact greedy reproduction.

**Question** — At fixed active depth and training budget, does training the router and experts together improve next-token agreement, full-output agreement or live latency? Does the effect depend on expert count or on the draft's width and quantization?

[V] denotes a checked configuration, schedule or observation. [E] denotes an estimate with stated assumptions. [U] denotes an unresolved question. The tables retain the planned comparisons and decision criteria.

[V] [Private dataset on Hugging Face](https://huggingface.co/datasets/mlemes/cpu-draft-specdec-fresh12/tree/3425a9343db90a1ffbf4d47cdf81ed2817d2fdb9) · Revision `3425a9343db90a1ffbf4d47cdf81ed2817d2fdb9`. The `prompts` configuration contains train, validation and test records. Join the `teacher` training configuration on `id` for the exact prompt and answer IDs. The two views refer to the same 6,378 training records. All six uploaded files were downloaded and verified by SHA-256.

## 1. Live experiment

[V] The core grid contains 18 conditions. Each profile has one shared baseline, then two training methods at each of four expert counts. A single expert has no routing decision, so there is one shared baseline per profile.

| Draft profile | 1 shared | 6 experts | 12 experts | 18 experts | 24 experts |
|---|---|---|---|---|---|
| Q8_0, width 1,536 | Shared | Independent and joint | Independent and joint | Independent and joint | Independent and joint |
| Q4_K_M, width 3,072 | Shared | Independent and joint | Independent and joint | Independent and joint | Independent and joint |

[V] Three controls bring the live total to **21**.

| Control | Comparison |
|---|---|
| GPU target alone | Reference greedy IDs, termination, latency and throughput |
| Original Q8 six-expert bank with natural cluster assignments | Compare with the token-balanced independent Q8 six-expert bank |
| Same balanced Q8 six-expert bank with permuted routes | Test routing while retaining the same weights and route histogram |

[V] The five-condition parent measured these controls plus shared Q8 and balanced independent Q8 at six experts. The extension added the remaining eight independent or shared conditions and eight joint conditions. The 16 new conditions ran in shuffled order within repeats. They used the earlier parent target's prompt order. Time drift can affect comparisons with it, particularly the Q8 six-expert joint comparison.

## 2. What changes during training

[V] Each 12-layer student is pruned from Qwen3-0.6B, with hidden size 512 and a 32,768-ID output head. Both use the Qwen3 tokenizer. Each profile starts from its own shared checkpoint trained four epochs on the same 6,378 examples and 1,000,000 distinct supervised answer positions. Teacher labels are greedy Qwen3-8B Q4_K_M outputs capped at 192 tokens. Prompt and padding tokens do not count toward the label budget.

[V] Adaptation uses two epochs, 2M supervised position visits per bank, AdamW at 0.00015 for the final six feed-forward networks (FFNs), gradient clipping at 1, and one example per expert update. Embeddings, attention, output head, normalization and earlier FFNs stay frozen. Quantization follows adaptation. One request activates one six-layer suffix, including in joint models.

| Method | How requests are assigned | What learns |
|---|---|---|
| Shared | Every example uses the same six FFNs | One suffix adapted on all examples |
| Independent | Training-only TF-IDF and spherical k-means, with whole examples assigned under a token quota. Inference selects the nearest center | Each suffix starts from the same base and trains separately. Matched counts share assignments across Q4 and Q8 |
| Joint | Start with the same TF-IDF centroid scores. A learned linear layer produces the routing scores. Training samples one route. Inference chooses the highest score | Prediction loss updates the chosen suffix and trains the router across experts. Assignment and load can change |

[V] The joint implementation uses a score-function gradient (REINFORCE). The linear router starts at ten times the identity with zero bias. Training samples from 80% softmax probabilities and 20% uniform exploration. The router updates after each window of up to 256 shuffled requests using the selected routes' mean answer-token cross-entropies relative to the previous window's average loss, initially zero. Router AdamW uses learning rate 0.03 and no weight decay. Requests are grouped by sampled route for GPU execution. Each suffix retains its own AdamW state in host memory while inactive. Inference uses CPU argmax without exploration.

[U] This compares two complete training procedures. Joint training also changes routing and exposure. The design cannot assign a difference solely to the optimizer, training order, or load balancing. The backbone is frozen in both procedures. Equal label budgets do not imply equal training times.

| Expert count | Experts / 12 workloads | [E] Positions per expert per epoch if perfectly balanced |
|---:|---:|---:|
| 1 | 0.083 | 1,000,000 |
| 6 | 0.5 | 166,667 |
| 12 | 1.0 | 83,333 |
| 18 | 1.5 | 55,556 |
| 24 | 2.0 | 41,667 |

[V] Experts have no prescribed domain. Report actual distinct training examples, token exposure, validation routes and test routes, including zeros. The independent quota permits a whole example to cross the threshold. Joint counts are learned and can be unequal.

## 3. Model size and cache controls

| Property | Q8_0 | Q4_K_M |
|---|---:|---:|
| [V] FFN width | 1,536 | 3,072 |
| [V] Active parameters outside the input embedding | 52,968,960 | 81,280,512 |
| [V] Stored base tensor bytes | 139,587,072 | 96,999,936 |
| [V] Packed bytes per six-layer suffix | 15,040,512 | 17,547,264 |
| [E] Active tensor bytes for one input row | 56,934,432 | 53,242,656 |
| [E] Upper bound for five input rows | 56,936,608 | 53,243,808 |

[E] Extra bank storage equals expert count times packed suffix bytes. The chosen suffix replaces existing slots. The footprint excludes KV state, temporary buffers and router state. [V] Q4_K_M uses 14 Q4_K and four Q6_K matrices in each adapted suffix. [U] More experts can increase weight-copy and routing costs.

[V] Six additional CPU-only controls use frozen bases before suffix adaptation.

| FFN width | Q4_K_M | Q6_K | Q8_0 |
|---:|:---:|:---:|:---:|
| 1,536 | Yes | Yes | Yes |
| 2,048 | Yes | Yes | — |
| 3,072 | Yes | — | — |

[V] This gives 25 CPU-probe conditions, comprising six frozen exports, 18 core banks and the original unbalanced Q8 six-expert bank. The GPU-only and permutation controls add no separate CPU probes. At each of five repeats, use 360 validation prompts at 14 L3 ways (84 MiB) and the same 36-prompt subset at four ways (24 MiB). Use at most the first 64 teacher-forced positions. Record top-1 agreement, prefill and decode timing, memory bandwidth monitoring (MBM) bytes per token, end-of-decode group occupancy, restart and swap flags. A0 counter validation and disjoint CAT allocations are prerequisites.

[V] Eligibility requires a five-token tensor estimate at most 84 MiB and an upper paired 95% bound below one for mean decode MBM traffic at 14 versus four ways. Failed eligibility stops the extension before live acquisition. An expert needs at least 30 distinct training examples. Fewer than five validation requests for any expert marks a bank diagnostic only. No held-out examples are reassigned to repair coverage. [U] Counters describe the group and cannot prove continuous residency of particular weights.

## 4. Workloads, holdout and generation

[V] There are 30 validation and 30 separate final prompts per workload, 360 per split. They use three instruction variants per workload with ten instances each. Single-turn tasks reverse record and instruction placement across splits. Chat retains its follow-up structure.

| Public source | Workloads |
|---|---|
| NOAA storm reports | Chat, instruction following, summarization, question answering, English-to-Portuguese translation |
| USGS earthquakes | JSON extraction, arithmetic, Python parsing |
| US Treasury and Brazilian central bank | English finance, Portuguese finance |
| Federal Register and Brazilian Chamber of Deputies | English law, Portuguese law |

[V] Training records date from May through December 2025. Holdouts use 2026 observations, filings or publications. The split guard screens source groups, normalized material, near-duplicates and repeated finance dates within workloads. The parent and length runs flagged no normalized target-answer collisions with training examples. [U] Source dates cannot prove that every passage first became public after the models' release. These constructed tasks reuse source families and instruction wording. The final prompts have already informed follow-up decisions through partial results. Treat all extensions as exploratory. Independent sealed evaluation remains required before publication.

[V] The GPU target is Qwen3-8B Q4_K_M. The CPU draft runs on six pinned cores with SMT off, the performance governor and 14 cache ways. Batch size is one. Use a 2,048-token context, greedy decoding, up to four sequential guesses per verification block, and end of generation or a 256-token cap. Seed 1234 controls training and scheduling. The local pipe timer spans routing to receipt of IDs, including tokenization, prefill, drafting, verification and rollback. Startup, recovery, counter reads and detokenization are excluded. Counter reads are attempted outside the live timer. Missing reads are recorded. First calls are separate from warm observations.

## 5. Analysis and conclusions allowed

1. **Joint versus independent** — [V] Compare the same profile and expert count on matched prompts. Report the difference in teacher-forced next-token agreement in percentage points and the ratio of independent to joint mean client time. A ratio above one favors joint training. Check greedy agreement, completion, output lengths and tail latency alongside the means.
2. **Expert scaling** — [V] Compare 6, 12, 18 and 24 within each profile and method, using the shared model as the common baseline. Include actual utilization and training exposure.
3. **Width and precision** — [V] For the independent banks compare the gain over each shared baseline and subtract the Q8 gain from the Q4 gain on each prompt. The live profiles change width and quantization together. Only the CPU controls isolate quantization at fixed weights.
4. **Correctness** — [V] Report exact returned token IDs plus identical termination against the same-repeat GPU target, first differing positions and prompt counts matching all five repeats. Draft acceptance measures proposed tokens. Exact reproduction requires all requests to match. Retain target-only decoding for applications requiring exact results if the gate fails.
5. **Completion and speed** — [V] Report capped versus naturally ended outputs, mean and p95 client time, prefill, decode, tokens per second, accepted proposals, matched-only and interruption-sensitive summaries, and per-workload results. JSON checks all five values and keys. Python checks syntax and signature without execution. [U] Other tasks have no semantic quality score.
6. **Uncertainty** — [V] For paired comparisons, group five repeats by prompt before resampling 10,000 times at seed zero for 95% percentile intervals. These intervals exclude retraining variability, multiple comparisons and changes in host conditions. One seed and repeated use of the development set limit generalization.

## 6. Schedule, recovery and evidence

| Completed work | Conditions | Warm observations | Separate first calls |
|---|---:|---:|---:|
| Live generation | 21 | 37,800 | 105 |
| CPU probes | 25 | 49,500 | 250 |
| Block length including fresh target | 4 | 7,200 | 20 |
| Total | — | 94,500 | 375 |

[V] These counts exclude validation reference generation, training, replay and discarded attempts. The original five-arm acquisition is separate from the 16-arm extension. The extension waited on the hardware lock and verified the parent summary and inputs before training. It shuffled all new arms within each repeat. All 25 probes passed the cache screen. Fourteen banks remained diagnostic because of validation coverage.

[V] Local run directory is `/mnt/hdd1/cpu-draft-specdec/runs/followup-20261217/`. The parent service is `specdec-followup-eval-20261217`. The extension is `specdec-expert-counts-20261217`. Check `controller.log` and `expert-counts.log`. Each committed request is synced. The joint trainer checks for a checkpoint after each router window once 60 seconds have elapsed and also saves at the final window. It saves expert weights and optimizer states, router, sampled routes, random state and metric offset. [U] Window time and disk writes can extend the interval. Relaunch after a reboot requires restoring the operator's host settings.

| Artifact under `expert-counts/` | Use |
|---|---|
| `manifest.json`, arm directories and `counts.json` | Configuration, source digests and exposure |
| `cache/summary.json`, `cache/joint_contrasts.json`, `cache/agreement_contrasts.json` | Eligibility and paired validation comparisons |
| `final/summary.json`, `final/agreement.json`, `final/expert_counts.json` | Combined live metrics, mismatches and paired timing comparisons |

[V] Repository implementation lives in `experiments/stage-b-distillation/b5-cache-behavior/configs/`. See `extend_experts.py`, `fit_joint.py`, `fit_sweep.py`, `expert_live.py` and `run_expert_counts.sh`. For the original data and local recovery procedure see `experiments/stage-b-distillation/b5-cache-behavior/followup.md`.

### Acquisition note · 17 December 2026

[V] The parent benchmark shared the desktop with development work. The full software test run overlapped repeat index 2 of the original six-way Q8 bank from 14:12:34 to 14:13:16 Brasília time. Data packaging and publication also overlapped that acquisition period. [U] These activities may affect timing. Keep the full results and check sensitivity to omitting repeat index 2 across all arms before interpreting small differences.

[V] [Repeat sensitivity](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/repeats.csv) shows that excluding repeat 2 changes shared Q8 from 1.024× to 1.021× and balanced Q8 from 1.018× to 1.030×. Their ordering is sensitive to repeat selection.

## 7. Block length comparison · December 18, 2026

[V] The [block experiment](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md#two-four-and-six-guesses) fixed the shared Q8 draft, suffix, target, test-set digest, cap and timing boundaries. It acquired the GPU target and maxima of 2, 4 and 6 sequential guesses in shuffled order in each repeat. Early termination and the cap can shorten a block. The denominator for acceptance is actual proposals. The reference for all three ratios is the newly acquired target.

[V] In five repeats the two-guess mean was 1,883.9 ms against 1,944.8 ms target-only. The speedup interval includes one. Four and six guesses were slower than target-only. The fresh four-guess mean increased relative to the earlier acquisition. Desktop work and swap activity limit interpretation. [U] A general best block length remains unknown. The six-guess run has whole-request group counters and no separate seven-row residency demonstration.
