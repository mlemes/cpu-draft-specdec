# More layers at lower precision

> [V] Historical development experiment. The [completed progressive sweep](results/progressive-20261216/notes.md) compares the selected bank and a matched shared control in live generation. The [subsequent 360-prompt comparison](results/followup-20261217/notes.md) covers Q8 and Q4 specialists and a separate shared-Q8 block-length test. The protocols and prompts differ.

[V] Development setup, 2026-12-15 local time. The [preparation manifest](configs/depth-inventory.json) pins eight exports, the separate paper reference, source checkpoints, input hashes and lookup map. Preparing files performs no inference. [V] The [completed monitored sweep](results/depth-20261216T030126Z/notes.md) reports timing, next-token agreement and group-level evidence of cache reuse.

## Candidate sizes

[V] Both dense students start from evenly spaced Qwen3-0.6B layers with width 512, FFN width 1,536, four query heads and one KV head. The 12-layer B5 and 18-layer B6 checkpoints share teacher data, schedule, seed and 96M-token budget. Their microbatch × accumulation settings differ (4 × 4 and 2 × 8), as do their training revisions. Compare quantizations within each checkpoint first. Treat cross-depth comparisons as exploratory. The paper's 12-layer JSON23 checkpoint used a different prose mix and appears separately.

| Final format | 12-layer stored MiB [V] | 12-layer active MiB [E] | 18-layer stored MiB [V] | 18-layer active MiB [E] |
|---|---:|---:|---:|---:|
| Q8_0 | 133.12 | 54.30 | 151.48 | 72.65 |
| Q6_K | 102.92 | 42.07 | 117.10 | 56.25 |
| Q5_K_M | 89.14 | 38.13 | 101.35 | 50.34 |
| Q4_K_M | 76.16 | 34.43 | 86.52 | 44.79 |

[V] Trained parameters excluding input embeddings and the integer map increase from 52,968,960 to 71,064,576. Each export comes directly from FP16. The three lower formats all use Q6_K for the output projection. [E] Active bytes count the GGUF tensor payloads including the I32 lookup plus one input row in place of the full input embedding. Five distinct rows give the five-token upper bound in the manifest. The worker disables CPU repacking. [U] Activations, scratch and KV state also occupy cache. [E] With FP16 K and V, one 128-dimensional head costs 512 bytes per layer per position, or 12 and 18 MiB at 2,048 positions. The raw worker logs list runtime buffers.

## Operator setup

[V] The project reserves root changes for the operator. Start from an unmounted resctrl, SMT on, no other CAT users, a quiet desktop and the performance governor. If another group exists or the default L3 mask differs from ffff, stop and coordinate with its owner. Run only the following setup and cleanup as operator. The benchmark itself runs unprivileged.

```bash
sudo mount -t resctrl resctrl /sys/fs/resctrl
cat /sys/fs/resctrl/schemata
echo off | sudo tee /sys/devices/system/cpu/smt/control
sudo mkdir /sys/fs/resctrl/draftbench
echo L3:0=c000 | sudo tee /sys/fs/resctrl/schemata
echo L3:0=3fff | sudo tee /sys/fs/resctrl/draftbench/schemata
sudo chown "$USER" /sys/fs/resctrl/draftbench/{tasks,schemata}
```

From the project root, use the prepared files. To regenerate them in a fresh directory under `$H/runs`, use `mkdir "$D"` then `"$P" "$B/configs/prepare_depth.py" "$D"` before compiling.

```bash
H=/mnt/hdd1/cpu-draft-specdec
D=$H/runs/depth-quant-20261216T0217Z
B=experiments/stage-b-distillation/b5-cache-behavior
P=$H/venv-train/bin/python
export PYTHONPATH=src:third_party/llama.cpp/gguf-py
L=$PWD/third_party/llama.cpp
g++ -std=c++17 -Wall -Wextra -Werror -O2 -I"$L/include" -I"$L/ggml/include" -I"$L/vendor" "$B/configs/draft_probe.cpp" -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" -lllama -lggml -o "$D/draft_probe"
"$P" "$B/configs/run_depth.py" "$D"
```

After the worker exits, including on interruption, the operator restores the starting state. Unmount only if mounted for this sweep and still unused by others.

```bash
sudo rmdir /sys/fs/resctrl/draftbench
echo L3:0=ffff | sudo tee /sys/fs/resctrl/schemata
echo on | sudo tee /sys/devices/system/cpu/smt/control
sudo umount /sys/fs/resctrl
```

## Measurement contract

- [V] The runner requires the [A0 validation pass](../../stage-a-feasibility/a0-counter-validation/results/a0-20261121T004958Z/summary.json), six physical cores and the dedicated group. CAT changes only that group's allocation over 1, 2, 4, 8 and 14 ways (6–84 MiB). The other two ways are for background tasks. Check the run manifest for swap activity. Only a complete run with no swap activity is eligible for controlled comparisons.
- [V] Five repeats with models shuffled within each ascending allocation, with the first request after loading reported separately. The first request has cold model execution state but no forced filesystem cache flush. Synthetic prefixes of 192 and 1,984 tokens share the same suffix of 64 single-token inputs, ending at 256 and 2,048 positions. Only these fixed traces support the CAT comparison.
- [V] At 14 ways the worker also replays five prompts per domain from the six-domain development run, seed 1234. No normalized prompt or chat user-turn substring matched any of the seven verified teacher inputs. The CPU draft scores archived greedy Qwen3-8B Q4_K_M tokens under teacher forcing. The last prefill logit scores token one. These matches measure next-token agreement only. [U] Speculative acceptance, client speedup and output quality remain separate questions.
- [V] Each row records MBM total bytes and LLC occupancy at prefill start, decode start and decode end. Counters cover the whole group. Compare warm MBM bytes per decode token and latency across allocations with occupancy alongside. Lower traffic at more ways supports cache reuse. Occupancy cannot establish the percentage of weight bytes resident. A0 found a roughly 0.23 traffic floor on its streaming control, which cannot be subtracted from model traffic.
- [V] Summary tuples hold the mean or paired latency ratio, then bootstrap 95% limits across five repeats. Repeats do not add independent prompts. Model-specific raw logs and predictions stay on the HDD. An incomplete run has no valid summary.
