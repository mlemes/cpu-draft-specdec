# B5 feed-forward width and final quantization

[Interpretation and limits](notes.md) · [Manifest](manifest.json) · [Per-request observations](metrics.jsonl) · [Intervals by trace and allocation](summary.json)

## Warm CPU measurements at 14 ways [V]

The fixed sequences end at 256 and 2,048 positions. Each pair below gives short / long. Times include the CPU argmax over the mapped output. Traffic is group MBM in MiB per decoded token. The first request of each load is separate.

| Draft | Mean ms/token | Median ms/token | MBM MiB/token | LLC MiB | Top-1 matches / 1,920 |
| --- | ---: | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 1.575 / 2.008 | 1.525 / 1.977 | 1.01 / 4.22 | 83.6 / 82.8 | 902 |
| L12-Q5_K_M | 1.581 / 1.980 | 1.553 / 1.948 | 0.01 / 0.35 | 82.7 / 82.5 | 896 |
| L12-Q4_K_M | 1.493 / 1.861 | 1.464 / 1.859 | 0.01 / 0.34 | 82.8 / 82.6 | 891 |
| L18-Q8_0 | 1.841 / 2.601 | 1.836 / 2.539 | 5.50 / 18.62 | 83.5 / 83.2 | 925 |
| L18-Q5_K_M | 1.863 / 2.458 | 1.855 / 2.450 | 0.06 / 3.11 | 82.9 / 82.8 | 921 |
| L18-Q4_K_M | 1.741 / 2.333 | 1.743 / 2.326 | 0.08 / 2.27 | 82.9 / 82.5 | 907 |
| W2560-Q8_0 | 1.746 / 2.226 | 1.735 / 2.228 | 8.51 / 16.20 | 83.2 / 83.0 | 914 |
| W2560-Q5_K_M | 1.739 / 2.180 | 1.729 / 2.143 | 0.62 / 3.81 | 83.3 / 83.0 | 905 |
| W2560-Q4_K_M | 1.609 / 2.148 | 1.592 / 2.052 | 0.05 / 1.53 | 82.7 / 82.7 | 886 |
| W3072-Q8_0 | 1.878 / 2.377 | 1.865 / 2.373 | 15.06 / 24.97 | 83.3 / 83.3 | 889 |
| W3072-Q5_K_M | 1.827 / 2.265 | 1.820 / 2.265 | 1.38 / 5.74 | 83.4 / 83.3 | 889 |
| W3072-Q4_K_M | 1.660 / 2.125 | 1.664 / 2.135 | 0.46 / 2.92 | 83.2 / 82.6 | 880 |

## Cache allocation sweep [V]

The columns show the nominal space granted to the worker group. Each entry gives mean MBM MiB per decoded token at short / long context. MBM includes all memory traffic attributed to the group.

| Draft | 6 MiB | 12 MiB | 24 MiB | 48 MiB | 84 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 59.40 / 70.22 | 56.43 / 67.48 | 44.28 / 55.75 | 18.61 / 29.88 | 1.01 / 4.22 |
| L12-Q5_K_M | 43.06 / 53.88 | 39.63 / 50.60 | 26.76 / 38.43 | 4.14 / 13.29 | 0.01 / 0.35 |
| L12-Q4_K_M | 39.19 / 50.06 | 35.52 / 46.51 | 22.39 / 34.26 | 3.55 / 11.05 | 0.01 / 0.34 |
| L18-Q8_0 | 78.84 / 95.10 | 76.97 / 92.88 | 65.48 / 82.04 | 42.15 / 61.02 | 5.50 / 18.62 |
| L18-Q5_K_M | 56.33 / 72.48 | 53.68 / 69.92 | 42.04 / 58.52 | 13.96 / 32.21 | 0.06 / 3.11 |
| L18-Q4_K_M | 50.71 / 66.85 | 47.88 / 64.07 | 35.72 / 52.56 | 9.43 / 26.15 | 0.08 / 2.27 |
| W2560-Q8_0 | 78.96 / 89.81 | 76.31 / 87.34 | 65.03 / 76.27 | 38.60 / 50.47 | 8.51 / 16.20 |
| W2560-Q5_K_M | 56.03 / 66.87 | 52.99 / 63.96 | 41.09 / 52.35 | 16.42 / 27.27 | 0.62 / 3.81 |
| W2560-Q4_K_M | 50.34 / 61.20 | 47.22 / 58.15 | 34.84 / 46.33 | 10.53 / 21.21 | 0.05 / 1.53 |
| W3072-Q8_0 | 88.59 / 99.53 | 86.24 / 97.23 | 75.24 / 86.41 | 48.76 / 60.78 | 15.06 / 24.97 |
| W3072-Q5_K_M | 62.57 / 73.44 | 59.80 / 70.83 | 48.25 / 59.38 | 21.33 / 33.15 | 1.38 / 5.74 |
| W3072-Q4_K_M | 55.98 / 66.85 | 53.05 / 64.02 | 41.06 / 52.39 | 15.69 / 26.75 | 0.46 / 2.92 |

## Timing by phase [V]

The first request per fresh process always uses the short trace. Each value is a mean across five loads at 14 ways. The worker does no filesystem cache flush.

| Draft | First prefill ms | First decode ms/token | Warm prefill ms, short / long |
| --- | ---: | ---: | ---: |
| L12-Q8_0 | 42.07 | 1.618 | 34.12 / 575.39 |
| L12-Q5_K_M | 35.68 | 1.576 | 30.03 / 515.18 |
| L12-Q4_K_M | 35.79 | 1.489 | 29.34 / 507.09 |
| L18-Q8_0 | 63.40 | 1.904 | 51.43 / 859.82 |
| L18-Q5_K_M | 49.26 | 1.991 | 44.34 / 767.07 |
| L18-Q4_K_M | 52.05 | 1.770 | 43.98 / 768.35 |
| W2560-Q8_0 | 53.65 | 1.821 | 47.82 / 714.14 |
| W2560-Q5_K_M | 48.56 | 1.810 | 39.04 / 615.56 |
| W2560-Q4_K_M | 43.23 | 1.674 | 43.62 / 631.12 |
| W3072-Q8_0 | 60.40 | 1.918 | 54.46 / 777.31 |
| W3072-Q5_K_M | 50.79 | 1.883 | 43.90 / 657.59 |
| W3072-Q4_K_M | 49.35 | 1.683 | 44.60 / 658.67 |

## Next-token agreement by domain [V]

Each domain has five prompts with 64 target positions apiece. Percentages are means across five repeats on the same prompts. Each position uses the original greedy target prefix. The synthetic sequences are excluded.

| Draft | general | pt_fin | json | code | math | translation | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 50.94% | 60.31% | 77.19% | 35.00% | 33.75% | 24.69% | 46.98% |
| L12-Q5_K_M | 49.38% | 60.00% | 75.94% | 33.75% | 35.00% | 25.94% | 46.67% |
| L12-Q4_K_M | 49.69% | 59.06% | 75.31% | 34.38% | 35.00% | 25.00% | 46.41% |
| L18-Q8_0 | 50.31% | 57.81% | 77.50% | 37.81% | 40.31% | 25.31% | 48.18% |
| L18-Q5_K_M | 50.62% | 56.88% | 77.50% | 37.81% | 39.69% | 25.31% | 47.97% |
| L18-Q4_K_M | 49.38% | 55.31% | 76.88% | 36.25% | 39.06% | 26.56% | 47.24% |
| W2560-Q8_0 | 54.69% | 58.44% | 77.19% | 34.06% | 38.44% | 22.81% | 47.60% |
| W2560-Q5_K_M | 53.44% | 57.50% | 75.94% | 33.44% | 38.44% | 24.06% | 47.14% |
| W2560-Q4_K_M | 53.44% | 55.31% | 75.62% | 32.81% | 37.19% | 22.50% | 46.15% |
| W3072-Q8_0 | 48.75% | 58.75% | 77.19% | 35.62% | 35.94% | 21.56% | 46.30% |
| W3072-Q5_K_M | 50.00% | 59.06% | 76.56% | 35.31% | 35.62% | 21.25% | 46.30% |
| W3072-Q4_K_M | 49.38% | 58.13% | 75.94% | 35.94% | 34.38% | 21.25% | 45.83% |

## Paired comparisons [V]

Latency ratios below one favor the candidate. Differences in agreement use percentage points. Brackets give 95% percentile intervals from 10,000 resamples with seed zero, pairing by repeat for latency and by prompt for agreement. These are exploratory intervals with one checkpoint per architecture, five timing repeats and 30 distinct development prompts.

| Candidate | Baseline | Short latency ratio | Long latency ratio | Agreement change |
| --- | ---: | ---: | ---: | ---: |
| L12-Q5_K_M | L12-Q8_0 | 1.004 [0.926, 1.075] | 0.986 [0.969, 0.999] | -0.312 [-0.990, 0.365] |
| L12-Q4_K_M | L12-Q8_0 | 0.948 [0.873, 1.013] | 0.927 [0.910, 0.943] | -0.573 [-1.250, 0.156] |
| L18-Q5_K_M | L18-Q8_0 | 1.012 [1.000, 1.023] | 0.945 [0.910, 0.970] | -0.208 [-0.729, 0.312] |
| L18-Q4_K_M | L18-Q8_0 | 0.945 [0.938, 0.953] | 0.897 [0.862, 0.926] | -0.938 [-1.667, -0.156] |
| W2560-Q5_K_M | W2560-Q8_0 | 0.996 [0.980, 1.012] | 0.979 [0.962, 1.003] | -0.469 [-1.198, 0.260] |
| W2560-Q4_K_M | W2560-Q8_0 | 0.922 [0.901, 0.946] | 0.965 [0.913, 1.035] | -1.458 [-2.188, -0.729] |
| W3072-Q5_K_M | W3072-Q8_0 | 0.973 [0.953, 0.994] | 0.953 [0.944, 0.961] | 0.000 [-0.625, 0.625] |
| W3072-Q4_K_M | W3072-Q8_0 | 0.884 [0.875, 0.893] | 0.894 [0.881, 0.908] | -0.469 [-1.198, 0.312] |

## Width at fixed format [V]

| Candidate | Baseline | Short latency ratio | Long latency ratio | Agreement change |
| --- | ---: | ---: | ---: | ---: |
| W2560-Q8_0 | L12-Q8_0 | 1.109 [1.040, 1.154] | 1.109 [1.084, 1.134] | 0.625 [-1.406, 2.865] |
| W2560-Q5_K_M | L12-Q5_K_M | 1.100 [1.056, 1.134] | 1.101 [1.090, 1.119] | 0.469 [-1.458, 2.552] |
| W2560-Q4_K_M | L12-Q4_K_M | 1.078 [1.028, 1.125] | 1.154 [1.094, 1.239] | -0.260 [-2.083, 1.615] |
| W3072-Q8_0 | L12-Q8_0 | 1.193 [1.111, 1.245] | 1.184 [1.150, 1.216] | -0.677 [-2.500, 1.094] |
| W3072-Q5_K_M | L12-Q5_K_M | 1.156 [1.110, 1.190] | 1.144 [1.109, 1.168] | -0.365 [-2.396, 1.667] |
| W3072-Q4_K_M | L12-Q4_K_M | 1.112 [1.074, 1.136] | 1.142 [1.135, 1.148] | -0.573 [-2.604, 1.510] |

## Similar parameter count across architectures [V]

Width 2,560 retains 12 layers and 71.84M learned weights outside the input embeddings. The 18-layer control retains width 1,536 and 71.06M. Their training microbatch sizes differ.

| Candidate | Baseline | Short latency ratio | Long latency ratio | Agreement change |
| --- | ---: | ---: | ---: | ---: |
| W2560-Q8_0 | L18-Q8_0 | 0.948 [0.938, 0.961] | 0.856 [0.824, 0.880] | -0.573 [-2.397, 1.199] |
| W2560-Q5_K_M | L18-Q5_K_M | 0.933 [0.922, 0.946] | 0.887 [0.869, 0.913] | -0.833 [-2.500, 0.833] |
| W2560-Q4_K_M | L18-Q4_K_M | 0.924 [0.907, 0.953] | 0.921 [0.871, 0.989] | -1.094 [-2.865, 0.521] |

## Lower precision in exchange for width [V]

These comparisons change both width and numerical format. They cannot identify the effect of either change in isolation.

| Candidate | Baseline | Short latency ratio | Long latency ratio | Agreement change |
| --- | ---: | ---: | ---: | ---: |
| W2560-Q5_K_M | L12-Q8_0 | 1.104 [1.051, 1.136] | 1.086 [1.064, 1.108] | 0.156 [-1.771, 2.292] |
| W2560-Q4_K_M | L12-Q8_0 | 1.022 [0.982, 1.047] | 1.070 [1.000, 1.159] | -0.833 [-2.656, 1.042] |
| W3072-Q5_K_M | L12-Q8_0 | 1.160 [1.103, 1.195] | 1.128 [1.101, 1.153] | -0.677 [-2.552, 1.250] |
| W3072-Q4_K_M | L12-Q8_0 | 1.054 [0.986, 1.096] | 1.059 [1.035, 1.083] | -1.146 [-3.021, 0.781] |

## Allocation and estimated active bytes [V, E]

Stored GGUF tensor bytes and parameter counts outside input embeddings exclude file headers. Active bytes estimate one embedding row, weights and the integer lookup. Short / long pairs show observed whole-group occupancy at 14 ways.

| Draft | Learned weights except input | Stored MiB | Active MiB [E] | Group LLC MiB |
| --- | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 52968960 | 133.12 | 54.30 | 83.57 / 82.75 |
| L12-Q5_K_M | 52968960 | 89.14 | 38.13 | 82.70 / 82.54 |
| L12-Q4_K_M | 52968960 | 76.16 | 34.43 | 82.81 / 82.59 |
| L18-Q8_0 | 71064576 | 151.48 | 72.65 | 83.50 / 83.22 |
| L18-Q5_K_M | 71064576 | 101.35 | 50.34 | 82.94 / 82.80 |
| L18-Q4_K_M | 71064576 | 86.52 | 44.79 | 82.91 / 82.50 |
| W2560-Q8_0 | 71843328 | 152.25 | 73.42 | 83.20 / 82.98 |
| W2560-Q5_K_M | 71843328 | 101.91 | 50.91 | 83.27 / 82.96 |
| W2560-Q4_K_M | 71843328 | 87.06 | 45.33 | 82.71 / 82.69 |
| W3072-Q8_0 | 81280512 | 161.81 | 82.98 | 83.34 / 83.34 |
| W3072-Q5_K_M | 81280512 | 108.30 | 57.29 | 83.44 / 83.34 |
| W3072-Q4_K_M | 81280512 | 92.51 | 50.78 | 83.25 / 82.58 |
