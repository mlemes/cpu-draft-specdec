# Pruned Qwen3 draft on a desktop GPU and CPU

[V] **Development results · December 18, 2026.** The shared draft remains the simplest reference. Six balanced specialists showed no clear latency advantage over it. Two guesses gave the lowest mean in the separate block comparison, with a higher p95 than the target alone. **Every speculative condition failed exact greedy reproduction.** Use the GPU target alone when identical outputs are required.

[Protocol](../../followup.md) · [Experiment plan](../../../../../docs/XP-plan.md) · [Per-workload CSV](workloads.csv) · [Repeat means](repeats.csv) · [Run fingerprints](run-index.json)

## What was compared

[V] A Ryzen 5 5500X3D ran a 12-layer, hidden-size 512 draft pruned from Qwen3-0.6B with a 32,768-ID head. The RTX 3070 ran greedy Qwen3-8B Q4_K_M. Both studies used batch one, six pinned physical cores, 14 of 16 L3 ways, a 2,048-token context, seed 1234, and generation to termination or 256 tokens. Each condition ran five repeats of the same 360 final prompts across 12 workloads. Each repeat's first call was excluded. Validation used 360 separate prompts.

[V] Speedup divides the study's mean target time by its mean condition time. The local timer starts before routing and ends on receipt of token IDs. It includes prefill, drafting, verification, rollback and pipe traffic. It excludes startup, recovery, counter sampling and detokenization. The paired 95% intervals resample 360 prompt means 10,000 times. They omit host drift, retraining uncertainty and multiple-comparison adjustments.

[V] **Exact** counts prompts whose token IDs and termination matched the same-repeat target in all five repeats. **Accepted** divides accepted guesses by actual proposals. **Validation top-1** averages per-prompt matches at up to 64 teacher-forced positions. They answer different questions. The original [60-prompt study](../progressive-20261216/notes.md) used fixed 64-token prefixes, a different timer and different prompts. Its 1.73× shared result cannot be pooled with these runs.

## Four guesses across 21 conditions

[V] [Live measurements](live.json) · [CPU probes](probes.json) · [Training exposure](training.json) · [Validation and live route counts](routing.json). Q8 means Q8_0 with 1,536-wide FFNs. Q4 means Q4_K_M with 3,072-wide FFNs. One suffix replaces the last six feed-forward networks per request. Routes used counts distinct final-set selections in repeat zero. The shuffled control reuses the balanced Q8 six-way bank without a separate validation probe.

| Condition | Validation top-1 | Routes used | Mean ms | p95 ms | Speedup [95% CI] | Accepted | Exact / 360 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU only | — | — | 1945.4 | 3433.0 | 1.000 [1.000, 1.000] | — | 360 |
| Q8 shared | 56.55% | 1 | 1899.6 | 3733.2 | 1.024 [1.004, 1.046] | 21.92% | 240 |
| Q8 independent 6 | 56.13% | 6 | 1910.2 | 3763.9 | 1.018 [0.996, 1.042] | 22.10% | 239 |
| Q8 independent 12 † | 55.55% | 10 | 1876.2 | 3736.3 | 1.037 [1.014, 1.060] | 21.36% | 241 |
| Q8 independent 18 † | 55.52% | 12 | 1876.1 | 3778.7 | 1.037 [1.015, 1.060] | 21.59% | 240 |
| Q8 independent 24 † | 55.24% | 15 | 1874.3 | 3773.2 | 1.038 [1.016, 1.060] | 21.55% | 241 |
| Q8 joint 6 † | 56.51% | 5 | 1915.7 | 3834.2 | 1.016 [0.991, 1.041] | 22.34% | 238 |
| Q8 joint 12 † | 56.39% | 9 | 1887.9 | 3742.5 | 1.030 [1.007, 1.054] | 22.26% | 236 |
| Q8 joint 18 † | 56.49% | 7 | 1882.6 | 3742.4 | 1.033 [1.010, 1.058] | 22.23% | 240 |
| Q8 joint 24 † | 56.82% | 5 | 1865.7 | 3744.5 | 1.043 [1.020, 1.067] | 22.19% | 241 |
| Q4 shared | 55.06% | 1 | 1965.7 | 3930.9 | 0.990 [0.968, 1.013] | 21.04% | 236 |
| Q4 independent 6 | 55.47% | 6 | 1966.9 | 4007.7 | 0.989 [0.969, 1.011] | 21.24% | 238 |
| Q4 independent 12 † | 54.94% | 10 | 1971.9 | 4004.3 | 0.987 [0.967, 1.007] | 20.64% | 239 |
| Q4 independent 18 † | 54.70% | 12 | 1996.1 | 3996.6 | 0.975 [0.954, 0.996] | 20.60% | 238 |
| Q4 independent 24 † | 54.46% | 15 | 2153.3 | 4225.4 | 0.903 [0.854, 0.945] | 20.54% | 237 |
| Q4 joint 6 † | 55.47% | 3 | 1954.9 | 3842.4 | 0.995 [0.974, 1.018] | 21.15% | 238 |
| Q4 joint 12 † | 55.61% | 10 | 1955.3 | 3951.4 | 0.995 [0.974, 1.017] | 21.22% | 240 |
| Q4 joint 18 † | 55.54% | 9 | 1957.3 | 3886.2 | 0.994 [0.972, 1.016] | 21.30% | 236 |
| Q4 joint 24 † | 55.88% | 10 | 2106.5 | 4126.5 | 0.924 [0.892, 0.955] | 21.30% | 239 |
| Q8 original 6 | 56.38% | 6 | 2002.7 | 3936.5 | 0.971 [0.944, 0.998] | 22.25% | 239 |
| Q8 shuffled 6 | — | 6 | 1949.2 | 3899.8 | 0.998 [0.978, 1.019] | 21.52% | 236 |

[V] **† Diagnostic only.** At least one expert received fewer than five validation requests. This affected all eight joint banks and both independent profiles at 12, 18 and 24 experts. The fastest observed joint Q8 bank sent 287 of 360 requests to one expert and used only five of 24. Its independent-to-joint time ratio was 1.005 [0.993, 1.016]. Its mean time cannot establish a benefit from increasing the bank to 24 specialists.

[V] The shared-to-balanced Q8 six-way time ratio was 0.994 [0.985, 1.003]. The shuffled-to-balanced ratio was 1.020 [1.009, 1.031]. Routing helped relative to shuffling in this acquisition without establishing an advantage over sharing. The balanced bank matched one fewer prompt than shared. All 20 drafts had higher p95 than target-only.

[V] At six independent experts, validation top-1 changed by +0.42 percentage points for Q4 and −0.42 for Q8 relative to each shared model. The [difference of gains](interaction.json) was +0.84 points [0.28, 1.38]. Both width and precision changed. The best Q4 validation result still fell below shared Q8. The [joint contrasts](joint.json) show higher validation top-1 in seven of eight comparisons, alongside sparse routing. At six Q4 experts the change was −0.006 points [−0.340, 0.332]. [U] The results do not isolate the effect of quantization or establish an improvement in task quality.

[V] The five original conditions ran before the 16 additional ones. The extension reused the original target measurements. Other desktop work overlapped the acquisition. Omitting repeat index 2 across conditions changes shared and balanced speedups to 1.021× and 1.030× respectively, reversing their point ordering. Only 311 of 1,800 paired sets remained after excluding any swap or restart flag across all 21 conditions. This filter changes the prompt mix.

## Two, four and six guesses

[V] [Fresh four-condition comparison](blocks.json) with 7,200 warm requests and 20 separate first calls. The shared Q8 weights, prompt IDs and cap stayed fixed. Each repeat shuffled conditions and prompts. This comparison reacquired its own GPU reference and four-guess control. There was no additional training or validation probe.

| Maximum guesses | Mean ms | p95 ms | Speedup [95% CI] | Accepted | Exact / 360 |
|---|---:|---:|---:|---:|---:|
| GPU only | 1944.8 | 3432.3 | 1.000 [1.000, 1.000] | — | 360 |
| 2 guesses | 1883.9 | 3469.7 | 1.032 [0.995, 1.068] | 34.18% | 237 |
| 4 guesses | 2142.9 | 4202.6 | 0.908 [0.861, 0.953] | 21.92% | 240 |
| 6 guesses | 2323.7 | 4639.5 | 0.837 [0.805, 0.868] | 15.82% | 240 |

[V] Two guesses took 0.879 [0.830, 0.930] times the four-guess mean, while six took 1.084 [1.025, 1.145] times that mean. The interval for two versus target-only includes parity. The two-guess p95 rose by 37.3 ms. Four guesses moved from 1.024× in the specialist study to 0.908× here despite the same weights. Target means differed by under 1 ms. Four-guess repeat means ranged from 1,886 to 2,408 ms here.

[V] No block worker restarted. Removing paired sets with any swap activity left 1,252 sets and gave 1.110×, 1.012× and 0.927× for two, four and six guesses. Large disk reads and other development work overlapped portions of the run. [U] These timing differences cannot be attributed to one cause. The primary analysis retains every completed warm call.

### Workloads

[V] Each cell gives speedup and exact prompts out of 30. The specialist study's shared four-guess column uses its own earlier target. The remaining columns use the block study's target. See [all 300 condition–workload rows](workloads.csv) for p95, acceptance, prefill, decode, lengths and cap counts.

| Workload | Earlier shared 4 | Fresh 2 | Fresh 4 | Fresh 6 |
|---|---:|---:|---:|---:|
| Chat | 0.88× · 17 | 0.94× · 15 | 0.65× · 17 | 0.75× · 17 |
| Instructions | 1.01× · 19 | 1.01× · 21 | 0.91× · 19 | 0.78× · 19 |
| Summarization | 1.02× · 20 | 0.83× · 19 | 0.98× · 20 | 0.85× · 20 |
| Translation | 1.09× · 15 | 1.12× · 12 | 1.06× · 15 | 0.89× · 15 |
| Question answering | 1.11× · 25 | 1.12× · 22 | 0.88× · 25 | 1.02× · 25 |
| Math | 1.19× · 24 | 1.17× · 22 | 1.07× · 24 | 0.89× · 24 |
| Python | 0.87× · 28 | 0.97× · 26 | 0.82× · 28 | 0.63× · 28 |
| JSON | 1.48× · 30 | 1.24× · 30 | 1.27× · 30 | 1.30× · 30 |
| Finance EN | 0.95× · 22 | 0.93× · 22 | 0.82× · 22 | 0.77× · 22 |
| Finance PT | 1.10× · 15 | 1.11× · 18 | 1.03× · 15 | 0.93× · 15 |
| Law EN | 0.93× · 17 | 0.99× · 17 | 0.87× · 17 | 0.77× · 17 |
| Law PT | 0.97× · 8 | 1.04× · 13 | 0.85× · 8 | 0.82× · 8 |

[V] JSON matched on all 30 prompts across these four columns. Six guesses had the highest JSON point estimate among the three fresh conditions, while chat, Python and both legal workloads slowed at six. The target hit the cap in 295 of 1,800 requests and each fresh draft in 285. The task checks cover five JSON fields and Python syntax and signature. [U] They do not measure general answer quality or establish an online rule for choosing block length.

## Cache evidence

[V] All 25 [CPU probe conditions](probes.json) passed the traffic and estimated-size screen. The [A0 validation](../../../../stage-a-feasibility/a0-counter-validation/results/a0-20261121T004958Z/summary.json) precedes these measurements. On 36 paired validation prompts, shared Q8 decode memory traffic at 84 MiB was 0.0334 times that at 24 MiB. The balanced Q8 six-way ratio was 0.0350. These are resctrl group measurements at fixed reference prefixes. [E] The one-row active tensor estimates are 56,934,432 B for Q8 and 53,242,656 B for Q4, excluding KV, scratch and routing. The five-row screen does not certify the longest block.

[V] The separate [live counters](block-counters.json) cover whole requests including prefill. Valid readings were available for 1,345 target, 1,295 two-guess, 1,324 four-guess and 1,326 six-guess requests out of 1,800 each. Missing pairs were excluded from counter summaries only. [U] Group occupancy cannot identify the weights resident throughout generation.

## Evidence boundaries

[V] [Run fingerprints](run-index.json) record manifest revisions, times and selected file digests. The parent checkout was recorded as `a108945`, the extension as `c0ecfb3` and the [block runner](https://github.com/mlemes/cpu-draft-specdec/tree/1bf1ce81d24eeab7b586027f7ef6345e470ae016/experiments/stage-b-distillation/b5-cache-behavior/configs) as `1bf1ce8`. Prefer file hashes for the acquired builds. The [protocol](../../followup.md) maps local sources to exports. Prompt text, generated answers, model files, training checkpoints and raw journals stay outside Git.

[V] The split checks excluded recorded group overlaps and screened normalized material. The parent and block target-answer collision lists were empty. Workloads reuse source families and wording. Some development results informed later choices. [U] Source dates alone cannot prove when every passage first became public. Independent sealed evaluation remains outstanding. No cause of a specific token disagreement follows from these aggregate rates.
