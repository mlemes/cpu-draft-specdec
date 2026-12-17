# Does keeping six more layers pay for lower precision?

[V] On this Ryzen 5 5500X3D, lower precision reduced memory traffic enough for the deeper draft to reuse much of its working set. All deeper variants still took longer per token than the matched 12-layer Q8_0 control. [U] This development probe does not establish a client speedup, a speculative acceptance rate or a percentage of weights in cache.

[All measurements and paired intervals](measurements.md) · [Protocol and footprint estimates](../../depth.md) · [Manifest](manifest.json) · [Per-request counters](metrics.jsonl) · [Summary](summary.json)

## Main comparison

- [V] The B5 and B6 students have 52,968,960 and 71,064,576 learned parameters outside input embeddings. They share the same teacher data, seed and effective batch size. Microbatch schedules and training revisions differ. The paper's separate Q8_0 student has a different training mix.
- [E] The 18-layer Q5_K_M model has a 50.34 MiB active tensor footprint versus 54.30 MiB for B5 Q8_0. These estimates include the integer lookup and one input row. [V] Runtime logs report 18 versus 12 MiB of KV allocation. CPU repacking was disabled in all arms. The lower-precision formats retain a Q6_K output projection.
- [V] With 84 MiB allocated, the deeper Q5 model took 21.5% longer on the short trace and 26.7% longer on the long trace. It matched 921 of 1,920 target tokens versus 902 for the control. The paired difference was +0.99 percentage points, with a 95% interval of −0.68 to +2.60. No deeper format showed a clear agreement gain over B5 Q8_0.
- [V] Within 18 layers, reducing Q8_0 to Q4_K_M lowered traffic from 7.54 to 0.27 MiB per token at short context and from 20.00 to 3.13 at long context. Decode time fell 5.8% and 9.3%. Agreement fell 0.94 percentage points, with an exploratory 95% interval of −1.67 to −0.16.
- [V] At 12 layers Q4_K_M gave the lowest average decode times, 1.478 and 1.869 ms/token, with 891 matches. Q6_K retained 900 matches at 1.514 and 1.918 ms/token. [U] Which draft yields the lowest request latency with a GPU verifier remains open.

## Measurement limits

[V] The primary run used six physical cores, SMT off, the performance governor, disjoint CAT masks and no swap activity. All 2,025 rows were checked against archived predictions, timing boundaries, model and trace hashes, and counter deltas. The 225 first requests, 450 warm fixed traces and 1,350 warm natural prompts each have group MBM and L3 occupancy readings at prefill start, decode start and decode end. All predicted ID lists were identical across repetitions for each model and trace. Agreement uses 30 distinct natural prompts, five per domain, teacher-forced for 64 target positions. Fixed sequences ending at 256 and 2,048 positions measure cache behavior separately.

[V] The group started at zero occupancy. The controller increased allocations from 1 to 14 ways, shuffling model order within each of five repeats per allocation. A helper generated traffic before the first prefill and exited before sampling. No inference window reported zero decode traffic. The mean MBM traffic fell at every allocation step for each model and both fixed traces. At 14 ways the nine models had similar group occupancy despite different traffic. A full cache alone is weak evidence of reuse.

[V] Warm fixed-trace readings at 1, 2, 4 and 8 ways exceeded nominal allocation in 264 of 360 cases, by up to about 1.3 MiB. At 14 ways the range was 81.2–83.7 MiB. [U] Occupancy is approximate and includes non-weight state. The cause of the excess is unresolved. Allocation and acquisition order covary. Prefer within-allocation comparisons. The intervals cover repeat or prompt sampling only and have no multiplicity adjustment.

[V] Three startup attempts stopped before measurements. A first completed sweep with randomly interleaved allocations exhibited implausible group occupancy after mask changes, reaching 79.6 MiB at one way. Two subsequent attempts waiting for zero occupancy between every worker timed out. These attempts were archived separately and excluded. The earlier complete sweep and the retained sweep gave the same greedy matches. Raw files live under the manifest's HDD path. The audit and table generator is stored at `/mnt/hdd1/cpu-draft-specdec/runs/depth-quant-20261216T0217Z/verify_results.py`.
