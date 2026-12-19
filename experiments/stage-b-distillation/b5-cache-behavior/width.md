# Wider feed-forward layers at lower precision

> [V] Historical development experiment. The [completed progressive sweep](results/progressive-20261216/notes.md) compares the selected bank and a matched shared control in live generation. The [subsequent 360-prompt comparison](results/followup-20261217/notes.md) covers Q8 and Q4 specialists and a separate shared-Q8 block-length test. The protocols and prompts differ.

[V] Development experiment, 2026-12-16. The [depth protocol](depth.md) supplies the controls, prompts, worker and cache measurement method. The new comparison retains 12 layers and changes only the number of intermediate SwiGLU neurons retained per layer during structured pruning of Qwen3-0.6B.

| Label | Layers | FFN width | Learned weights excluding input [V] | Q8_0 [E] | Q5_K_M [E] | Q4_K_M [E] |
|---|---:|---:|---:|---:|---:|---:|
| L12 | 12 | 1,536 | 52,968,960 | 54.30 | 38.13 | 34.43 |
| L18 | 18 | 1,536 | 71,064,576 | 72.65 | 50.34 | 44.79 |
| W2560 | 12 | 2,560 | 71,843,328 | 73.42 | 50.91 | 45.33 |
| W3072 | 12 | 3,072 | 81,280,512 | 82.98 | 57.29 | 50.78 |

[E] The last three columns estimate MiB per token from tensor payloads, one input row and the integer lookup. The worker disables repacking. These estimates exclude non-weight traffic. [V] All formats come directly from FP16. Q4_K_M and Q5_K_M retain the output projection at Q6_K. The input tokenizer and output ID map stay fixed.

## Controls

- [V] L12 is the original B5 student. W2560 retains the highest-ranked 2,560 neurons per layer by the product of up- and down-projection weight norms. W3072 retains the entire feed-forward width. The hidden size, layer selection, grouped attention and output subset stay fixed. All three use four sequences per microbatch with four accumulation steps. L18 uses two times eight and provides a similar parameter count to W2560. Comparisons to L18 include both depth and width changes.
- [V] The new runs reuse the B5 teacher shards and optimizer schedule with seed zero, 5,860 steps and 96,010,240 tokens. The old periodic Hermes evaluations are disabled. The six-domain development traces were screened against all seven teacher inputs. Thirty natural prompts provide 1,920 teacher-forced next-token positions. No sealed prompts are used.
- [V] The GPU training process runs in the monitored group. Host readings every 30 seconds include explicit gaps when counters are unavailable. They describe GPU training host activity only. Every CPU request instead requires valid MBM and occupancy readings around prefill and decode. The controller also records system swap counters at both ends of each request.
- [V] The CPU sweep holds six physical cores, SMT off and the performance governor. Allocations increase from 1 to 14 ways. The model order is shuffled within every repeat and allocation. Timing and cache curves use the same synthetic suffix at 256 and 2,048 final positions. The first request of each model load is separate. [U] Ascending allocation order can confound time effects. Group occupancy cannot identify the fraction of weights resident.

## Reproduction

[V] Run from the project root after [operator setup](depth.md#operator-setup). The original working directory is `/mnt/hdd1/cpu-draft-specdec/runs/width-quant-20261216T1258Z`. Use a fresh one for another training run. Preparation uses the pinned [depth inventory](configs/depth-inventory.json) and existing B5 data on the HDD.

```bash
set -euo pipefail
H=/mnt/hdd1/cpu-draft-specdec
W=$H/runs/width-quant-$(date -u +%Y%m%dT%H%M%SZ)
B=experiments/stage-b-distillation/b5-cache-behavior
P=$H/venv-train/bin/python
export PYTHONPATH=src:third_party/llama.cpp/gguf-py:"$B/configs"
mkdir "$W"
"$P" -u "$B/configs/train_width.py" "$W" 2560 3072 2>&1 | tee "$W/train.log"
"$P" -u "$B/configs/prepare_width.py" "$W"
"$P" -u "$B/configs/run_depth.py" "$W"
```

[V] The probe prints its result directory at completion. Use the operator cleanup commands in the depth protocol when finished.

[V] The [first sweep](results/width-20261216T150208Z/notes.md) and [repeat](results/width-20261216T151542Z/notes.md) cover the same 12 arms and 30 natural prompts.
