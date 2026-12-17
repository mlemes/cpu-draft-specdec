# Request-level specialization on twelve workloads

[V] Development only · [Protocol and training distribution](../../specialists.md) · [Sources](sources.json) · [Manifest](manifest.json) · [Observations](metrics.jsonl) · [Summary](summary.json)

[V] One shared draft and 46 separately optimized final FFNs produced five configurations. The frozen target provided 3,512 greedy positions over 60 evaluation prompts. The draft always received the correct target prefix. Every configuration produced identical argmax IDs across its repeats and matched allocation controls. These measurements address next-token agreement. They cannot establish speculative acceptance, answer quality, exact returned text or end-to-end speed.

## Agreement [V]

| Available | Used on evaluation | Matched positions | Mean per prompt | Paired difference vs 1 in percentage points (95% CI) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 1,797 | 48.85% | baseline |
| 3 | 3 | 1,791 | 48.76% | −0.10 [−0.61, +0.42] |
| 6 | 6 | 1,783 | 48.43% | −0.43 [−1.02, +0.16] |
| 12 | 12 | 1,785 | 48.53% | −0.32 [−0.98, +0.33] |
| 24 | 15 | 1,780 | 48.38% | −0.47 [−1.14, +0.20] |

[V] Each prompt gets equal weight in the mean, so it differs from matches divided by 3,512. Intervals resample the same 60 prompt IDs in pairs, with 10,000 draws and seed zero. The five repeats measure runtime variability and add no independent examples. At K = 12, the learned assignment exactly separated the twelve templates. Six of the 24 blocks saw only one training example apiece. [U] A bigger or less templated training set could give a different result. Keep K = 1 as the reference. No larger bank demonstrated a clear gain.

## Memory and time [V]

| K | Warm decode ms/token | Group LLC MiB at decode end | Matched 24 MiB traffic | Matched 84 MiB traffic | 84 / 24 traffic ratio (95% CI) |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.42 | 78.16 | 43.65 | 1.55 | 0.0356 [0.0351, 0.0360] |
| 3 | 3.03 | 79.74 | 43.65 | 1.61 | 0.0368 [0.0362, 0.0374] |
| 6 | 3.05 | 80.61 | 43.67 | 1.44 | 0.0329 [0.0324, 0.0334] |
| 12 | 3.23 | 81.15 | 43.70 | 1.44 | 0.0329 [0.0324, 0.0334] |
| 24 | 3.17 | 81.16 | 43.67 | 1.51 | 0.0347 [0.0341, 0.0353] |

[V] Timing and occupancy average all 60 warm prompts at 84 MiB. The two traffic columns give resctrl group MBM MiB per decoded token on the same 12 prompts, one per workload, with paired prompt bootstrap intervals on their ratio. The decrease supports strong cache reuse. The counters cover the entire group. [U] They cannot show which bytes of the selected 2.39 MiB block remained in L3. Six of 1,850 requests saw system swap counters move. First requests, prefill, domain breakdowns, switches and per-request counters are recorded separately. Blocked execution and host noise limit timing comparisons.

[V] From local log timestamps, training plus export took about 53 seconds and CPU replay took 8 minutes 25 seconds. Teacher generation is separate. In a functional check, switching 0 → 1 → 0 in the 12-block bank reproduced each corresponding static GGUF's predictions at all 53 positions. Two positions changed between blocks. Evidence is in `/mnt/hdd1/cpu-draft-specdec/runs/fresh12-20261216/check_bank/` and `bankcheck.log` in its parent. The training and teacher manifests are in sibling directories `fit/` and `labels/`.

[V] Q8_0 and FFN width 1,536 were fixed for this sweep. In an [earlier, different comparison](../width-20261216T151542Z/notes.md), width 2,560 at Q5_K_M had 905 matches against 902 for the smaller Q8_0 draft and took 8.6–10.4% longer per token. [U] The specialist results do not resolve the best width or quantization.
