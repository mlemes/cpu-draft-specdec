# Progressive sweep results · December 17, 2026 UTC

[V] Development run `progressive-20261216` completed at 02:38:28 UTC. All 22 configurations passed the validation traffic criterion. On the 60 held-out prompts, the shared draft was 1.73× as fast as the target alone. The six-specialist bank was 1.71× as fast. The paired comparison does not establish a speed benefit from the bank, and both reproduced target-only IDs on 50 prompts.

[Protocol](../../progressive.md) · [Source snapshots](sources.json) · [Manifest](manifest.json) · [Validation](screens.json) · [Selection](selection.json) · [Request metrics](metrics.jsonl) · [Final summary](summary.json) · [Offline audit](../../../../../emc2-2027/audit_sweep.py)

## Live generation

[V] Each arm ran the same 60 prompts in five paired repeats at batch one, 2,048 context and 64 greedy tokens. Four guesses per speculative round. All 1,200 warm requests reached the cap. The first request in each arm and repeat is separate (20 total). Client time spans route choice through receipt of IDs on a synchronous local pipe, including the counter handshake. Startup, retry and discarded attempts are outside this timer. First-token computation belongs to prefill. Component averages omit some client overhead.

| Arm | Prefill ms | Decode ms | Client ms | p95 ms | Target / arm [95% CI] | Accepted proposals | Exact IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU target | 56.0 | 826.3 | 882.6 | 904.8 | 1.000 | — | 60/60 |
| Shared | 86.0 | 423.4 | 510.5 | 727.8 | 1.729 [1.639, 1.821] | 68.78% | 50/60 |
| Clustered | 89.3 | 424.4 | 515.1 | 728.3 | 1.713 [1.629, 1.801] | 68.55% | 50/60 |
| Shuffled | 87.7 | 430.4 | 519.2 | 736.5 | 1.700 [1.609, 1.798] | 67.10% | 49/60 |

[V] Exact IDs compares entire returned sequences against the same-repeat target-only reference. Outputs were stable across repeats for each arm and prompt. The corresponding counts over 300 warm observations are 250, 250 and 245. Proposal acceptance pools accepted and proposed tokens across calls. Neither metric scores task quality. [V] [Matched-prefix replay](../../followup.md) reproduced some first differences by changing only the last target batch. [U] This leaves other differences unexplained.

[V] The shared / clustered ratio of mean client times was **0.991 [0.975, 1.008]**. Shuffled / clustered was **1.008 [0.987, 1.030]**. Values above one favor clustering. Percentile intervals resample 60 prompt IDs 10,000 times with paired arms and all repeats grouped (seed zero). The p95 is the 285th ordered observation of 300. The intervals quantify variation across these prompts, without accounting for model retraining or the selection process.

### Interruptions and sensitivity

[V] MBM sometimes returned `Unavailable`. The controller discarded the incomplete request and restarted the worker, replaying warmup before resuming. The final run marked 316 warm rows immediately after restart (target 68, shared 89, clustered 77, shuffled 82). Two shuffled requests saw swap counter changes. Excluding each prompt–repeat set with any such flag across the four arms kept 100 sets covering 50 prompts. Aggregate target / shared was 1.724, target / clustered 1.722 and shared / clustered 0.999. This post-hoc subset changes workload weights. It cannot rule out restart bias. The main table retains every committed warm row.

[V] Four earlier interruptions occurred during validation. The Q4 1M stage retained 234 verified measurements before a test suite overlapped a recovery attempt. We archived the 26 affected observations off-repository and reran that interval. Each screening arm has 370 distinct records across its two allocations, including separate first requests. The retry procedure is documented in [recovery](../../progressive.md#missing-counter-readings).

## Workload breakdown

[V] Each row has only five distinct prompts. Ratios compare mean local client times over 25 matched calls. The last column counts exact sequences among five prompts. English and Portuguese financial and legal workloads use different source records and tasks, so their differences cannot isolate language.

| Workload | Target / shared | Target / clustered | Clustered exact IDs |
|---|---:|---:|---:|
| chat | 1.297 | 1.331 | 3/5 |
| finance_en | 2.121 | 2.231 | 4/5 |
| finance_pt | 2.097 | 2.018 | 2/5 |
| instruction | 1.582 | 1.562 | 4/5 |
| json | 2.136 | 2.112 | 5/5 |
| law_en | 1.691 | 1.600 | 5/5 |
| law_pt | 1.863 | 1.835 | 4/5 |
| math | 2.079 | 2.040 | 5/5 |
| python | 2.128 | 2.025 | 5/5 |
| qa | 1.553 | 1.591 | 3/5 |
| summary | 1.400 | 1.394 | 5/5 |
| translation | 1.480 | 1.458 | 5/5 |

## Selection and cache evidence

[V] We screened 9 profile/budget configurations, 11 additional bank/depth combinations and 2 further selectors. A shared control adapts the same FFN layers on all training prompts. Only multi-specialist candidates could advance from the second stage. The last comparison used a depth-matched shared control, even though adapting 12 shared FFNs gave the highest validation agreement. The 11 shuffled controls require no additional training. The search did not cross every factor.

[V] Rows show teacher-forced top-1 agreement on 60 validation prompts, distinct routes used, mean draft decode microseconds per token at 14 ways, mean group occupancy at decode end in MiB and the ratio of group MBM bytes/token at 14 versus 4 ways on 12 matched prompts. The latter includes its paired 95% interval. The last column gives the agreement difference against shuffled routes in percentage points. The controller required the traffic upper bound below one. These counters cannot identify which weights stayed in cache.

| Quant / width | Labels | K | FFNs | Router | Used | Top-1 % | µs/tok | MiB | MBM ratio [95% CI] | Δ pp |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M / 3072 | 10K | 1 | 1 | shared | 1 | 12.86 | 2752 | 80.34 | 0.0257 [0.0245, 0.0272] | — |
| Q4_K_M / 3072 | 100K | 1 | 1 | shared | 1 | 60.91 | 2027 | 80.64 | 0.0284 [0.0269, 0.0302] | — |
| Q4_K_M / 3072 | 1000K | 1 | 1 | shared | 1 | 85.44 | 2107 | 80.79 | 0.0253 [0.0241, 0.0267] | — |
| Q6_K / 2048 | 10K | 1 | 1 | shared | 1 | 28.31 | 1752 | 80.99 | 0.0221 [0.0210, 0.0233] | — |
| Q6_K / 2048 | 100K | 1 | 1 | shared | 1 | 64.19 | 1757 | 81.15 | 0.0220 [0.0211, 0.0229] | — |
| Q6_K / 2048 | 1000K | 1 | 1 | shared | 1 | 80.70 | 1775 | 81.18 | 0.0232 [0.0223, 0.0242] | — |
| Q8_0 / 1536 | 10K | 1 | 1 | shared | 1 | 17.84 | 1700 | 80.83 | 0.0331 [0.0318, 0.0346] | — |
| Q8_0 / 1536 | 100K | 1 | 1 | shared | 1 | 63.57 | 1700 | 81.36 | 0.0333 [0.0320, 0.0347] | — |
| Q8_0 / 1536 | 1000K | 1 | 1 | shared | 1 | 85.83 | 1694 | 81.07 | 0.0338 [0.0328, 0.0349] | — |
| Q8_0 / 1536 | 1000K | 1 | 6 | shared | 1 | 86.33 | 1709 | 81.33 | 0.0337 [0.0326, 0.0349] | — |
| Q8_0 / 1536 | 1000K | 1 | 12 | shared | 1 | 86.59 | 1648 | 81.77 | 0.0333 [0.0320, 0.0347] | — |
| Q8_0 / 1536 | 1000K | 6 | 1 | cluster | 6 | 85.94 | 1697 | 81.68 | 0.0345 [0.0332, 0.0360] | 1.35 |
| Q8_0 / 1536 | 1000K | 6 | 6 | cluster | 6 | 86.20 | 1710 | 82.37 | 0.0359 [0.0342, 0.0379] | 1.17 |
| Q8_0 / 1536 | 1000K | 6 | 12 | cluster | 6 | 85.78 | 1685 | 82.33 | 0.0346 [0.0331, 0.0364] | 1.48 |
| Q8_0 / 1536 | 1000K | 12 | 1 | cluster | 9 | 85.99 | 1739 | 81.77 | 0.0363 [0.0351, 0.0376] | 1.35 |
| Q8_0 / 1536 | 1000K | 12 | 6 | cluster | 9 | 85.83 | 1657 | 82.30 | 0.0331 [0.0316, 0.0346] | 0.89 |
| Q8_0 / 1536 | 1000K | 12 | 12 | cluster | 9 | 86.07 | 1683 | 82.46 | 0.0350 [0.0336, 0.0365] | 1.64 |
| Q8_0 / 1536 | 1000K | 24 | 1 | cluster | 14 | 85.78 | 1679 | 81.83 | 0.0336 [0.0324, 0.0350] | 1.30 |
| Q8_0 / 1536 | 1000K | 24 | 6 | cluster | 14 | 85.96 | 1707 | 82.17 | 0.0335 [0.0325, 0.0348] | 1.07 |
| Q8_0 / 1536 | 1000K | 24 | 12 | cluster | 14 | 85.62 | 1702 | 82.42 | 0.0354 [0.0341, 0.0371] | 1.41 |
| Q8_0 / 1536 | 1000K | 6 | 6 | domain | 6 | 85.91 | 1697 | 82.22 | 0.0335 [0.0323, 0.0350] | 0.96 |
| Q8_0 / 1536 | 1000K | 6 | 6 | neural | 6 | 85.91 | 1732 | 82.35 | 0.0338 [0.0326, 0.0354] | 0.96 |

[V] The selected bank used Q8_0, FFN width 1,536, 1M unique supervised positions, six clusters and the last six FFNs. Its validation advantage over shuffled routes was 1.17 percentage points [0.52, 1.85]. Both neural and known-domain routing scored 85.91%. These were exploratory selection comparisons. Precision and width changed together.

[V] The shared GGUF stores 139,587,072 tensor bytes. The bank stores 90,243,072 extra bytes for six 15,040,512-byte suffixes, copied into existing slots as needed. [E] The layout estimate is 56,934,432 bytes per token with one input row, or at most 56,936,608 across five different input rows. This excludes non-weight state such as KV cache and temporary buffers. [U] Neither the instantaneous weight residency nor the per-tensor miss rate was measured.

## Evidence and reproduction

[V] Run `python3 -I emc2-2027/audit_sweep.py` from the checkout root. The public metrics retain timings, pair IDs, counts, counter samples and lengths. Full generated token arrays are represented by SHA-256 of compact JSON arrays. The audit uses these digests to reproduce agreement without distributing text. Validation summaries retain per-prompt scores and the digests of the local acquisition files. The source index identifies 47 input snapshots. The manifest records the checkout before uncommitted changes, the frozen llama.cpp revision and artifact digests. Full local records remain under `/mnt/hdd1/cpu-draft-specdec/runs/progressive-20261216/`.

[U] Independent sealed evaluation, full attribution of divergent IDs and quality scoring are outstanding. The final set was excluded from model ranking but participated in contamination checks. The separate HTTP run uses other inputs, weights and timing boundaries.
