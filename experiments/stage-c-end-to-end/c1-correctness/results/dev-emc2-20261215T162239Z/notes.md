# Six-domain greedy development probe, 2026-12-15

> [V] This HTTP experiment is separate from the [later twelve-workload pipe comparison](../../../../stage-b-distillation/b5-cache-behavior/results/progressive-20261216/notes.md). Each uses its own target-only timings.

[V] All 18,180 scored responses paired and verified. The warm comparison has six arms, six workloads, 100 prompts per workload and five repeats. There are also 180 separately recorded cold probes. [Manifest](manifest.json) · [Metrics](metrics.jsonl) · [Summary](summary.json) · [Paper and audit](../../../../../emc2-2027/README.md)

[V] The student remained frozen. Its original teacher input included 91 of the old 100 Hermes evaluation prompts and answers. The corrected input contains zero. For this evaluation we replaced those requests with JSON Mode Verifiable and screened all six workloads against all five teacher inputs by normalized substring. No collisions were found. [U] Cross-source differences cannot identify how much leakage affected the original speedup.

## Warm client speedup over target alone [V]

Higher than one means less total time. Each cell compares the same prompt IDs and repeat numbers. The local HTTP timer spans request construction through parsing the complete response, including token IDs. CPU2, CPU4 and CPU6 use six CPU draft threads and two, four or six guesses. The GPU draft uses four guesses. Lookup is trigram history with up to four proposals.

| Workload | CPU2 | CPU4 | CPU6 | GPU4 | Lookup |
|---|---:|---:|---:|---:|---:|
| English | 0.98 | 0.96 | 0.89 | 1.06 | 1.09 |
| Copom | 1.07 | 1.11 | 1.07 | 1.26 | 1.11 |
| JSON | 1.16 | 1.34 | 1.35 | 1.55 | 1.13 |
| Python | 0.82 | 0.77 | 0.72 | 0.84 | 1.07 |
| Math | 0.87 | 0.77 | 0.75 | 0.87 | 1.06 |
| English to Brazilian Portuguese | 0.77 | 0.70 | 0.65 | 0.76 | 1.01 |

[V] JSON CPU6 reached 1.65× decode, 1.36× server and 1.35× client. At six guesses all 500 JSON calls matched the reference text and IDs, and 485 were faster. The direct CPU4 / CPU6 client-time ratio was 1.006 [0.989, 1.023]. Across the original three workload types, retrospective 2/2/6 selection took 1,270.12 s versus 1,272.04 s for fixed four. This calculation assumes free knowledge of the workload.

[V] The four-guess CPU student reproduced 445/600 strings and 444/600 ID lists. Lookup reproduced 491/600 of each. Warm repetitions were identical within each arm and prompt. On translation-093, CPU4, CPU6 and GPU4 returned the reference text with different IDs beginning at position 50. The Python, math and translation sets test workload behavior only. No generated code was executed.

[V] Empirical client p95 for English CPU2 was 1,101 ms versus 976 ms target-only. Copom CPU6 rose to 1,101 ms from 996 ms despite a shorter mean. All 15 warm requests over two seconds were retained, 11 of them in the first CPU2 acquisition. SMT was on and CAT was unavailable, with desktop GPU clients and 31 pages swapped out, zero in. [U] Individual causes of stalls and divergence remain unknown. This is development evidence under the authorized conditions. Formal C1 and sealed publication gates remain open.
