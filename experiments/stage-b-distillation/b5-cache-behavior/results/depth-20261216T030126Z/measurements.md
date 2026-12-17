# B5 depth and final quantization

[Interpretation and limits](notes.md) · [Manifest](manifest.json) · [Per-request observations](metrics.jsonl) · [Intervals by trace and allocation](summary.json)

## Warm CPU measurements at 14 ways [V]

The fixed sequences end at 256 and 2,048 positions. Each pair below gives short / long. Times include the CPU argmax over the mapped output. Traffic is group MBM in MiB per decoded token. The first request of each load is separate.

| Draft | Mean ms/token | Median ms/token | MBM MiB/token | LLC MiB | Top-1 matches / 1,920 |
| --- | ---: | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 1.539 / 1.973 | 1.537 / 1.972 | 2.89 / 6.24 | 82.9 / 82.4 | 902 |
| L12-Q6_K | 1.514 / 1.918 | 1.504 / 1.919 | 0.54 / 2.08 | 83.1 / 82.8 | 900 |
| L12-Q5_K_M | 1.560 / 1.978 | 1.559 / 1.989 | 0.01 / 0.43 | 82.8 / 81.8 | 896 |
| L12-Q4_K_M | 1.478 / 1.869 | 1.472 / 1.871 | 0.02 / 0.39 | 82.8 / 82.4 | 891 |
| L18-Q8_0 | 1.863 / 2.641 | 1.864 / 2.563 | 7.54 / 20.00 | 83.2 / 83.2 | 925 |
| L18-Q6_K | 1.813 / 2.467 | 1.816 / 2.435 | 3.36 / 10.23 | 83.1 / 82.6 | 922 |
| L18-Q5_K_M | 1.870 / 2.499 | 1.870 / 2.496 | 0.92 / 5.89 | 83.1 / 82.7 | 921 |
| L18-Q4_K_M | 1.755 / 2.396 | 1.744 / 2.392 | 0.27 / 3.13 | 83.0 / 82.3 | 907 |
| paper-Q8_0 | 1.551 / 1.990 | 1.534 / 1.979 | 0.28 / 2.59 | 83.1 / 82.8 | 884 |

## Cache allocation sweep [V]

The columns show the nominal space granted to the worker group. Each entry gives mean MBM MiB per decoded token at short / long context. MBM includes all memory traffic attributed to the group.

| Draft | 6 MiB | 12 MiB | 24 MiB | 48 MiB | 84 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 59.39 / 70.25 | 56.22 / 67.29 | 44.05 / 55.55 | 19.52 / 30.31 | 2.89 / 6.24 |
| L12-Q6_K | 47.10 / 57.93 | 43.52 / 54.54 | 30.97 / 42.60 | 9.04 / 18.29 | 0.54 / 2.08 |
| L12-Q5_K_M | 43.13 / 54.01 | 39.61 / 50.65 | 26.45 / 38.38 | 4.71 / 13.44 | 0.01 / 0.43 |
| L12-Q4_K_M | 39.39 / 50.29 | 35.54 / 46.64 | 22.58 / 34.36 | 3.64 / 11.64 | 0.02 / 0.39 |
| L18-Q8_0 | 78.93 / 95.21 | 76.66 / 92.91 | 65.38 / 82.04 | 38.54 / 56.03 | 7.54 / 20.00 |
| L18-Q6_K | 62.33 / 78.53 | 59.56 / 75.80 | 48.05 / 64.74 | 22.22 / 38.73 | 3.36 / 10.23 |
| L18-Q5_K_M | 56.49 / 72.68 | 53.61 / 69.84 | 41.76 / 58.40 | 16.19 / 32.49 | 0.92 / 5.89 |
| L18-Q4_K_M | 50.80 / 67.01 | 47.87 / 64.12 | 35.63 / 52.50 | 10.82 / 26.49 | 0.27 / 3.13 |
| paper-Q8_0 | 59.46 / 70.32 | 56.37 / 67.45 | 44.46 / 55.81 | 16.93 / 29.54 | 0.28 / 2.59 |

## Timing by phase [V]

The first request per fresh process always uses the short trace. Each value is a mean across five loads at 14 ways. The worker does no filesystem cache flush.

| Draft | First prefill ms | First decode ms/token | Warm prefill ms, short / long |
| --- | ---: | ---: | ---: |
| L12-Q8_0 | 43.98 | 1.649 | 34.20 / 581.91 |
| L12-Q6_K | 37.36 | 1.520 | 31.98 / 538.25 |
| L12-Q5_K_M | 34.53 | 1.746 | 29.43 / 511.59 |
| L12-Q4_K_M | 38.64 | 1.529 | 29.90 / 508.27 |
| L18-Q8_0 | 59.13 | 1.943 | 55.42 / 867.77 |
| L18-Q6_K | 61.33 | 1.821 | 51.73 / 811.39 |
| L18-Q5_K_M | 60.16 | 1.879 | 45.72 / 773.04 |
| L18-Q4_K_M | 50.50 | 1.826 | 45.96 / 776.12 |
| paper-Q8_0 | 50.62 | 1.579 | 34.45 / 581.20 |

## Next-token agreement by domain [V]

Each domain has five prompts with 64 target positions apiece. Percentages are means across five repeats on the same prompts. Each position uses the original greedy target prefix. The synthetic sequences are excluded.

| Draft | general | pt_fin | json | code | math | translation | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 50.94% | 60.31% | 77.19% | 35.00% | 33.75% | 24.69% | 46.98% |
| L12-Q6_K | 50.00% | 60.31% | 76.56% | 35.31% | 34.06% | 25.00% | 46.88% |
| L12-Q5_K_M | 49.38% | 60.00% | 75.94% | 33.75% | 35.00% | 25.94% | 46.67% |
| L12-Q4_K_M | 49.69% | 59.06% | 75.31% | 34.38% | 35.00% | 25.00% | 46.41% |
| L18-Q8_0 | 50.31% | 57.81% | 77.50% | 37.81% | 40.31% | 25.31% | 48.18% |
| L18-Q6_K | 50.31% | 58.44% | 77.19% | 36.88% | 39.69% | 25.62% | 48.02% |
| L18-Q5_K_M | 50.62% | 56.88% | 77.50% | 37.81% | 39.69% | 25.31% | 47.97% |
| L18-Q4_K_M | 49.38% | 55.31% | 76.88% | 36.25% | 39.06% | 26.56% | 47.24% |
| paper-Q8_0 | 48.44% | 57.50% | 77.19% | 38.12% | 32.50% | 22.50% | 46.04% |

## Paired comparisons [V]

Latency ratios below one favor the candidate. Differences in agreement use percentage points. Brackets give 95% percentile intervals from 10,000 resamples with seed zero, pairing by repeat for latency and by prompt for agreement. These are exploratory intervals with one checkpoint per depth, five timing repeats and 30 distinct development prompts.

| Candidate | Baseline | Short latency ratio | Long latency ratio | Agreement change |
| --- | ---: | ---: | ---: | ---: |
| L12-Q6_K | L12-Q8_0 | 0.984 [0.974, 0.993] | 0.972 [0.967, 0.976] | -0.104 [-0.625, 0.365] |
| L12-Q5_K_M | L12-Q8_0 | 1.013 [1.009, 1.017] | 1.002 [0.987, 1.016] | -0.312 [-0.990, 0.365] |
| L12-Q4_K_M | L12-Q8_0 | 0.960 [0.954, 0.968] | 0.947 [0.941, 0.953] | -0.573 [-1.250, 0.156] |
| L18-Q6_K | L18-Q8_0 | 0.973 [0.968, 0.978] | 0.934 [0.868, 0.986] | -0.156 [-0.677, 0.365] |
| L18-Q5_K_M | L18-Q8_0 | 1.004 [1.000, 1.007] | 0.946 [0.885, 0.984] | -0.208 [-0.729, 0.312] |
| L18-Q4_K_M | L18-Q8_0 | 0.942 [0.937, 0.948] | 0.907 [0.849, 0.954] | -0.938 [-1.667, -0.156] |
| L18-Q8_0 | L12-Q8_0 | 1.210 [1.208, 1.213] | 1.339 [1.290, 1.427] | 1.198 [-0.417, 2.917] |
| L18-Q6_K | L12-Q6_K | 1.197 [1.182, 1.213] | 1.286 [1.266, 1.320] | 1.146 [-0.208, 2.500] |
| L18-Q5_K_M | L12-Q5_K_M | 1.199 [1.193, 1.203] | 1.264 [1.248, 1.276] | 1.302 [-0.365, 2.917] |
| L18-Q4_K_M | L12-Q4_K_M | 1.187 [1.173, 1.200] | 1.282 [1.264, 1.302] | 0.833 [-0.990, 2.708] |

## Lower precision in exchange for depth [V]

These comparisons change both depth and numerical format. They address the practical trade-off. They cannot identify the effect of either change in isolation.

| Candidate | Baseline | Short latency ratio | Long latency ratio | Agreement change |
| --- | ---: | ---: | ---: | ---: |
| L18-Q6_K | L12-Q8_0 | 1.178 [1.172, 1.185] | 1.250 [1.228, 1.280] | 1.042 [-0.469, 2.552] |
| L18-Q5_K_M | L12-Q8_0 | 1.215 [1.209, 1.221] | 1.267 [1.252, 1.282] | 0.990 [-0.677, 2.604] |
| L18-Q4_K_M | L12-Q8_0 | 1.140 [1.136, 1.147] | 1.214 [1.200, 1.235] | 0.260 [-1.510, 2.083] |
