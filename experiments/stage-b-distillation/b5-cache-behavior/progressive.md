# Progressive CPU draft sweep

[V] **Completed December 17, 2026 UTC.** [Results and sensitivity analysis](results/progressive-20261216/notes.md) · [Final summary](results/progressive-20261216/summary.json) · [Screening evidence](results/progressive-20261216/screens.json). The shared and clustered drafts achieved 1.73× and 1.71× over target alone. Both matched 50 of 60 greedy sequences.

[V] [Diagnostic replay](followup.md) covers the original fixed-prefix study. The [completed specialist and length results](results/followup-20261217/notes.md) use 360 prompts with a 256-token cap and separate target timings.

[V] Development protocol, 2026-12-16. [Candidate generator](../../../src/train/sweep.py) · [Controller](configs/progressive_run.py) · [Live comparison](configs/final_sweep.py)

## Data

[V] The [builder](../../../src/data/progressive.py) uses dated 2025 observations, agency decisions, and bill filings after 2025-04-29. The two 2026 partitions contain five validation and five final prompts per workload. The final set has a separate target process and is screened for collisions. It is a development holdout. The independent sealed evaluation remains outstanding.

| Tasks | Underlying evidence |
|---|---|
| Chat, instruction following, summarization, QA and English to Brazilian Portuguese translation | NOAA Storm Events, one event per episode with a distinct narrative |
| JSON, arithmetic and Python | USGS earthquake reports with observed origin times, event IDs and depths |
| English and Portuguese finance | US Treasury yields by date and maturity pair, BCB currency observations at open and close |
| English and Portuguese law | US Federal Register rule publications and Brazilian Câmara bill filings by presentation date |

[V] Record URLs, snapshot hashes and observation dates are in the input JSONL. For legal tasks the new event is the publication or filing. Earlier legal authorities can recur. Market observations can share a date within a split. Common task wording can be informative to the router. Test responses are used for contamination screening only before the final comparison. [U] Semantic overlap beyond the implemented screens and training corpus membership of the base models remain unknown.

[V] [Teacher generation](configs/label_sweep.py) uses the same frozen greedy Qwen3-8B Q4_K_M on the GPU with 192 answer tokens maximum for training and 64 for evaluation. The training pool has 15,448 candidate rows, consumed as needed. Exclude duplicate normalized completions and held-out response matches. Count supervised positions on distinct training examples, excluding prompt tokens, padding and extra optimization epochs. Each workload receives one twelfth of 10,000, 100,000 or 1,000,000 positions, differing by at most one token. Truncate only the final answer per workload to meet the exact budget. Each smaller budget is a prefix per workload of a larger budget. A shortfall stops the run.

## Selection

[V] Three paired width and quantization profiles are Q8_0 at 1,536, Q6_K at 2,048 and Q4_K_M at 3,072. Profile comparisons jointly change capacity and quantization. The pruned student has 12 layers. The profile-specific head retains training answer IDs, then fills from the base vocabulary. Every shared checkpoint uses four epochs. Each bank uses two more passes of the same examples, updating just the final 1, 6 or 12 FFNs.

[V] The candidate space is 270 configurations, including 27 K = 1 controls. All stages advanced and the schedule screened 22 distinct configurations. The 11 extra random evaluations permute a bank's assignments across validation IDs with seed 1234, preserving utilization. Random assignment gets no training.

1. Screen all nine profile and budget pairs at K = 1 with one adapted FFN. Keep one pair.
2. At the retained pair cross K = 1, 6, 12, 24 with the three FFN depths. Reuse the matching control. Route K > 1 with prompt TF-IDF and spherical k-means. Advance the best multi-specialist configuration to compare routers.
3. At that K and depth compare clustering with known-domain assignment and a two-layer neural classifier trained to predict the latter from prompt words. The neural and known-domain selectors share the domain-trained bank. The [fixed domain pairs](configs/sweep_routes.py) at K = 6 become one route per domain at K = 12. At K = 24 split each training domain by prompt clustering. Only clustering and neural selection compete for deployment.
4. Compare the selected multi-specialist bank on the reserved prompts with target-only, matched K = 1 and a random permutation of the selected bank. Report all four arms even if the multi-specialist model loses.

[V] Each validation arm must fit an estimated 84 MiB active tensor budget and have an upper paired 95% bootstrap bound below 1 for the 84 MiB to 24 MiB decode MBM traffic ratio on one matched prompt per workload. Rank eligible candidates by mean per-prompt teacher-forced top-1 agreement, then lower decode latency and finally the candidate key. No eligible arm stops that stage. Ranking is an exploratory selection rule. It can miss interactions and does not establish significance or end-to-end benefit.

[V] The CPU probe loads only the chosen FFN suffix into writable slots, with no CPU repacking. It measures group occupancy and MBM at prefill and decode boundaries, separating first requests and five warm repeats. Group counters do not identify individual resident tensors. The 60-prompt final comparison uses a local synchronous pipe, greedy generation, four guesses per round and five paired repeats with shuffled arms. Client timing includes the router, IPC, the counter handshake, prefill, drafting, GPU verification and rollback. The first token is predicted during prefill. Compare exact returned token IDs against the same-repeat target-only baseline. Check divergence before interpreting speed. GPU label generation and training telemetry describe host activity only.

## Local execution

[V] The operator's [cache partition](depth.md#operator-setup) must remain in place during the run. The completed user service was `specdec-progressive-20261216`. The workspace is `/mnt/hdd1/cpu-draft-specdec/runs/progressive-20261216`. Its `controller.log` records milestones. The initial label pass also has `label.log`. Check `labels/train/rows.jsonl` for distinct responses and `labels/train/<budget>.jsonl` for completed subsets. Model directories contain manifests, corpora hashes, training telemetry and checkpoints. The `screen-*/` directories hold raw predictions, metrics and summaries. The three selection records are `profile.json`, `specialists.json` and `routing.json`. The endpoint is `final/summary.json`. Preserve incomplete stage directories for diagnosis.

[V] The prepared directory contains the two compiled workers and the full input pool. For a fresh directory, copy the preserved `raw/` snapshots, then run the following from the project root with `W` pointing at that directory.

```bash
set -euo pipefail
C=experiments/stage-b-distillation/b5-cache-behavior/configs
H=/mnt/hdd1/cpu-draft-specdec
export PYTHONPATH="$PWD/src:$PWD/third_party/llama.cpp/gguf-py:$PWD/$C"
"$H/venv-train/bin/python" -m data.progressive "$W" "$H/runs/fresh12-20261216"
L=third_party/llama.cpp; g++ -DSPECIALISTS -std=c++17 -Wall -Wextra -Werror -O2 -I"$L/src" -I"$L/include" -I"$L/ggml/include" -I"$L/vendor" "$C/draft_probe.cpp" -L"$L/build/bin" -Wl,-rpath,"$PWD/$L/build/bin" -lllama -lggml -lggml-base -o "$W/specialist_probe"
L=third_party/llama.cpp; g++ -std=c++17 -Wall -Wextra -Werror -O2 -I"$L/src" -I"$L/include" -I"$L/ggml/include" -I"$L/vendor" "$C/live_sweep.cpp" -L"$L/build/bin" -Wl,-rpath,"$PWD/$L/build/bin" -lllama -lggml -lggml-base -o "$W/live_sweep"
"$C/run_progressive.sh" "$W"
```

## Power-loss recovery

[V] This run is complete. For an interrupted run after reboot, restore the [operator setup](depth.md#operator-setup) and the performance governor. From the repository root, restart the same user service with the existing run directory. Leave its contents intact. The controller takes an exclusive lock and checks host settings before running work.

```bash
W=/mnt/hdd1/cpu-draft-specdec/runs/progressive-20261216
C=experiments/stage-b-distillation/b5-cache-behavior/configs
systemd-run --user --collect --unit=specdec-progressive-20261216 --working-directory="$PWD" --property="StandardOutput=append:$W/controller.log" --property="StandardError=append:$W/controller.log" "$PWD/$C/run_progressive.sh" "$W"
systemctl --user status specdec-progressive-20261216
```

- [V] Labeling syncs each metric and accepted response. On restart it retries an uncommitted response. The active run records the original and replacement labeler hashes in `recovery/label-upgrade.json`.
- [V] Training checks for a save after each batch, with a 60-second interval between completing a checkpoint and starting the next. `resume.pt` holds the current trainable weights, AdamW state, random generator states, epoch, batch progress and metrics offset. Finishing a specialist syncs its packed weights before advancing the checkpoint. Restart discards any uncommitted tail. A finished shared checkpoint survives interrupted GGUF export.
- [V] Screening and final evaluation sync each request outside its timing window. The final request commits after worker exit checks. Interrupted arms repeat warmup, mark the first new measurement with `after_restart`, and rebuild combined metrics from the journals. Unterminated records are archived as `*.torn*`. Invalid complete records stop recovery.
- [U] Time spent writing checkpoints depends on the disk. The interval is a target for training work between saves. The service requires manual relaunch after reboot. These files share the same disk and cannot protect against disk failure.

### Missing counter readings

[V] During screening and final evaluation, an exact `Unavailable` reading from MBM or LLC occupancy invalidates the request. The controller closes the worker, records the counter path, journal offset and retry number in `controller.log`, and starts a fresh worker with the same configuration. It repeats counter priming and the usual recovery warmup before collecting new measurements. No timing window spans a retry. The first new row after a saved prefix carries `after_restart`. Three retries without a new committed row stop the run. Malformed readings, host validation failures and persistent counter priming failures still stop it immediately after their existing checks.
