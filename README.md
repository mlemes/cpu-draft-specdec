# CPU drafting for a GPU language model on a desktop

[V] **Development results · December 18, 2026.** On a Ryzen 5 5500X3D and RTX 3070, the shared Q8 draft and the balanced six-specialist bank had similar mean latency. Two guesses gave the lowest mean latency in the separate block-length study. **No draft matched the GPU target on all 360 prompts.** Use the target alone when exact greedy output matters.

[Full results](experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md) · [Workloads](experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/workloads.csv) · [Experiment plan](docs/XP-plan.md) · [Protocol](experiments/stage-b-distillation/b5-cache-behavior/followup.md) · [Private development dataset](https://huggingface.co/datasets/mlemes/cpu-draft-specdec-fresh12)

## Pruned Qwen3 draft on 360 prompts

[V] Six CPU cores ran a 12-layer draft pruned from Qwen3-0.6B. Greedy Qwen3-8B Q4_K_M ran on the GPU. Each study used the same 12 workloads, five repeats per prompt and a 256-token cap. The local pipe timer runs from routing to receipt of IDs. Speedup is the study's target mean divided by the row mean. Exact counts require matching token IDs and termination in all five repeats.

| Study | Condition | Mean ms | p95 ms | Speedup [paired 95% CI] | Exact / 360 |
|---|---|---:|---:|---:|---:|
| Specialists | Target only | 1945.4 | 3433.0 | 1.000× | 360 |
| Specialists | Shared Q8, 4 guesses | 1899.6 | 3733.2 | 1.024× [1.004, 1.046] | 240 |
| Specialists | Balanced Q8, 6 experts, 4 guesses | 1910.2 | 3763.9 | 1.018× [0.996, 1.042] | 239 |
| Block length | Fresh target only | 1944.8 | 3432.3 | 1.000× | 360 |
| Block length | Shared Q8, 2 guesses | 1883.9 | 3469.7 | 1.032× [0.995, 1.068] | 237 |
| Block length | Shared Q8, 4 guesses | 2142.9 | 4202.6 | 0.908× [0.861, 0.953] | 240 |
| Block length | Shared Q8, 6 guesses | 2323.7 | 4639.5 | 0.837× [0.805, 0.868] | 240 |

[V] The shared-to-balanced time ratio was 0.994 [0.985, 1.003]. Of 21 live conditions, 14 banks missed the validation coverage threshold, including all eight joint banks. The joint Q8 bank with 24 experts used only five on the final set. All 25 CPU probes passed the memory-traffic screen. [U] Group counters cannot prove continuous L3 residency.

[V] The two-guess interval includes parity and its p95 exceeded the target's. Four guesses produced different timings across acquisitions. See [repeat means](experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/repeats.csv) for variation and [the block comparison](experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md#two-four-and-six-guesses) for swap sensitivity. JSON benefited at every length on these prompts. Six guesses slowed chat, Python and both legal workloads. [U] A general routing policy and task quality remain unverified.

## Earlier 60-prompt study in the EMC² draft

[Work-in-progress paper](emc2-2027/preview/paper.pdf) · [Source and audit](emc2-2027/README.md) · [Original results](experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/notes.md) · [Protocol](experiments/stage-b-distillation/b5-cache-behavior/progressive.md)

[V] **[Review and follow-up](experiments/stage-b-distillation/b5-cache-behavior/followup.md)** · The original numbers measure 64-token prefixes. The five Python fixtures and five JSON objects were incomplete. Both main drafts returned identical IDs to each other. Replaying the final verification block reproduced five shared and four routed disagreements on sequential history. The later study uses a fresh target baseline and allows longer answers.

[V] Batch one, greedy Qwen3-8B Q4_K_M on CUDA, 64 generated tokens and up to four sequential CPU guesses per round. Six threads use a 12-layer Q8_0 draft pruned from Qwen3-0.6B. We selected the configuration on 60 validation prompts, then compared four conditions on 60 different prompts from 12 workloads. Times include the local pipe exchange, prefill, routing, verification and rollback. They exclude startup and recovery time.

| Condition | Mean client ms | p95 ms | Speedup [paired 95% CI] | Exact token sequences |
|---|---:|---:|---:|---:|
| GPU target only | 882.6 | 904.8 | 1.00× | 60/60 |
| Shared CPU draft | 510.5 | 727.8 | 1.73× [1.64, 1.82] | 50/60 |
| Six specialists | 515.1 | 728.3 | 1.71× [1.63, 1.80] | 50/60 |
| Same bank, shuffled routes | 519.2 | 736.5 | 1.70× [1.61, 1.80] | 49/60 |

[V] Five repeats per prompt gave 1,200 warm requests. Exact sequences were stable within each condition. The direct shared / specialist time ratio was 0.991 [0.975, 1.008]. There is no clear latency advantage for specialization. After excluding complete sets touched by worker restart flags or swap activity, both drafts gave 1.72× on the remaining 100 matched sets. [U] Output quality, the remaining causes of disagreement and performance under independent sealed evaluation remain open.

[V] The selected bank adapts the last six feed-forward layers after training on 1M distinct supervised positions. Both drafts generated much less group memory traffic under an 84 MiB cache allocation than at 24 MiB. [E] Active tensor layout is about 56.93 MB per token. [U] The counters cannot establish residency of particular weights.

## Other experiments

- [V] [Earlier six-workload HTTP study](experiments/stage-c-end-to-end/c1-correctness/results/dev-emc2-20261215T162239Z/notes.md) used a different frozen 96M-token student. JSON at six guesses gave 1.65× decode throughput and 1.35× localhost client speedup. Python, math and translation slowed at all three tested CPU lengths. Keep its ratios separate from the pipe study.
- [V] [Depth](experiments/stage-b-distillation/b5-cache-behavior/depth.md), [width](experiments/stage-b-distillation/b5-cache-behavior/width.md) and [routing pilot](experiments/stage-b-distillation/b5-cache-behavior/specialists.md) tested design choices before the 22-configuration sweep.
- [V] [KAN and weight-editing results](docs/article-kan.md) cover the earlier offline B10 and B11 studies.

## Evaluation correction (2026-12-15)

[V] We withdrew the historical Hermes results and the mixed 60-prompt text agreement counts from the submission. The original student training input contained 91 of the 100 Hermes requests and their reference answers. [Split correction and development protocol](docs/proposal.md#design-change-2026-12-15-json-split-correction-and-expanded-development-probe).

[V] New development workloads cover WikiText, Copom, independently sourced JSON, Python completion, math and translation. [EMC² evidence and limitations](emc2-2027/evidence-ledger.md). [U] Generalization beyond these prompts and the cause of greedy divergence remain open.

## Next steps

[U] The cause of some greedy disagreements remains open. Replay the first differing token at matched prefixes and repeat the comparison under independently sealed evaluation.

## Project documentation

- [Research proposal and dated decisions](docs/proposal.md)
- [Architecture](docs/architecture.md) and [data flow](docs/data_flow.md)
- [Historical desktop article](docs/article.md) and [KAN implementation](docs/specs/b10-ffn-variants.md)
