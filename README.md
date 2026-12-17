# CPU drafting for a GPU language model on a desktop

[V] **[Updated experiment plan](docs/XP-plan.md)** · The December 17 follow-up compares independent and joint training at 6, 12, 18 and 24 experts on Q8 and Q4 drafts. The schedule covers 21 live and 25 CPU-probe conditions. [Private development dataset](https://huggingface.co/datasets/mlemes/cpu-draft-specdec-fresh12). [U] The expanded study is in progress.

[V] **Development results · December 17, 2026.** On a Ryzen 5 5500X3D and RTX 3070, a shared CPU draft reduced mean local request time from 883 to 510 ms. Routing to six specialists took 515 ms. **Both drafts were faster than the GPU target alone, but each changed the greedy token sequence on 10 of 60 prompts.**

[EMC² work-in-progress paper](emc2-2027/preview/paper.pdf) · [Source and audit](emc2-2027/README.md) · [Complete results](experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/notes.md) · [Protocol](experiments/stage-b-distillation/b5-cache-behavior/progressive.md)

## Final comparison

[V] **[Review and follow-up](experiments/stage-b-distillation/b5-cache-behavior/followup.md)** · The original numbers measure 64-token prefixes. The five Python fixtures and five JSON objects were incomplete. Both main drafts returned identical IDs to each other. Replaying the final verification block reproduced five shared and four routed disagreements on sequential history. The follow-up has 360 validation and 360 final prompts, a balanced specialist bank and separate counter probes. [U] New performance results are pending.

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

[U] Replay the first divergent target decision at a matched prefix, repeat the comparison under independently sealed evaluation, and test whether batching or overlap changes the sequential result.

## Project documentation

- [Research proposal and dated decisions](docs/proposal.md)
- [Architecture](docs/architecture.md) and [data flow](docs/data_flow.md)
- [Historical desktop article](docs/article.md) and [KAN implementation](docs/specs/b10-ffn-variants.md)
