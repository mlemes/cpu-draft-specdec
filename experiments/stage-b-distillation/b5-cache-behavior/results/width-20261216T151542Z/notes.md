# Does width pay for lower precision?

[V] **Keep the 1,536-wide control for now.** Both new widths reduced traffic with lower precision. At 84 MiB neither yielded a clear gain in next-token agreement or faster mean CPU drafting than L12 Q8_0. At a similar parameter count the 12-layer, 2,560-wide student was faster than the deeper 18-layer control. This narrows the design choice without establishing speculative speedup.

[Repeat measurements](measurements.md) · [First measurements](../width-20261216T150208Z/measurements.md) · [Setup and controls](../../width.md) · [Manifest](manifest.json) · [Observations](metrics.jsonl) · [Summary](summary.json)

## Trade-off at 84 MiB [V]

- The 2,560-wide Q5_K_M draft retained 71.84M learned weights outside the input embeddings, up from 52.97M. [E] Estimated active payload fell from 54.30 to 50.91 MiB. [V] At short and long context it took 10.4% and 8.6% longer than L12 Q8_0 in this repeat. The first sweep found 11.2% and 7.7%. Its 905 versus 902 next-token matches out of 1,920 correspond to +0.16 percentage points with a paired 95% interval of −1.77 to +2.29. There are only 30 distinct prompts across six domains.
- Holding 2,560 width fixed, Q5_K_M reduced group memory traffic from 8.51 to 0.62 MiB per token on the short trace and from 16.20 to 3.81 on the long trace. This saved little CPU time. At the same Q5_K_M format, W2560 took 6.7% and 11.3% less time than L18 in this sweep. Their widths, depths and training microbatch schedules differ.
- W3072 Q4_K_M reduced group traffic from 15.06 to 0.46 and 24.97 to 2.92 MiB/token relative to its own Q8_0 export. It matched 880 positions. The standard L12 Q4_K_M was fastest on both fixed traces in both sweeps, matching 891 positions.
- Each new model trained for 5,860 steps on 96,010,240 tokens. All 228 teacher shard files matched their recorded hashes. The initial non-FFN tensors were identical to B5. All final tensors were finite. GPU training had host swap activity and five unavailable host readings in 241 samples. GPU training telemetry is excluded from CPU cache comparisons.

## Audit and limitations

[V] The two sweeps have the same 12 arms, randomization seed and prompts. Both started at zero observed group occupancy. All 5,400 requests have valid counter samples at prefill start, decode start and decode end. Every predicted ID list agreed across repeats and sweeps. These are repeated measurements of the same checkpoints.

[V] The repeat had 11 system swap reads and no writes. Ten reads overlapped W3072 Q8_0 at eight ways on fixed-2048 in repeat 2 and one overlapped W2560 Q8_0 at 14 ways on general-055 in repeat 1. Neither sweep had swap activity in any of the 240 warm fixed-trace windows at 14 ways. All rows are retained. Treat both sweeps as development runs.

[U] Allocation order and time covary. Whole-group occupancy sometimes exceeds nominal capacity and includes other buffers. It cannot determine the percentage of weights resident. Agreement measures teacher-forced top-1 predictions. Client latency, acceptance and task quality remain open. The audit script and training checks are stored under the working directory in the setup document.
