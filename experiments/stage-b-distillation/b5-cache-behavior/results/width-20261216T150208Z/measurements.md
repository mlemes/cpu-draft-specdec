# B5 feed-forward width and final quantization

[Interpretation and limits](notes.md) · [Manifest](manifest.json) · [Per-request observations](metrics.jsonl) · [Intervals by trace and allocation](summary.json)

## Warm CPU measurements at 14 ways [V]

The fixed sequences end at 256 and 2,048 positions. Each pair below gives short / long. Times include the CPU argmax over the mapped output. Traffic is group MBM in MiB per decoded token. The first request of each load is separate.

| Draft | Mean ms/token | Median ms/token | MBM MiB/token | LLC MiB | Top-1 matches / 1,920 |
| --- | ---: | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 1.554 / 1.991 | 1.540 / 1.991 | 1.00 / 4.21 | 82.9 / 82.6 | 902 |
| L12-Q5_K_M | 1.582 / 1.963 | 1.552 / 1.946 | 0.01 / 0.35 | 83.0 / 82.3 | 896 |
| L12-Q4_K_M | 1.514 / 1.880 | 1.464 / 1.861 | 0.01 / 0.37 | 82.9 / 81.9 | 891 |
| L18-Q8_0 | 1.907 / 2.552 | 1.847 / 2.539 | 5.48 / 18.48 | 83.3 / 83.2 | 925 |
| L18-Q5_K_M | 1.890 / 2.497 | 1.909 / 2.458 | 0.05 / 3.35 | 82.7 / 82.4 | 921 |
| L18-Q4_K_M | 1.729 / 2.326 | 1.727 / 2.321 | 0.07 / 2.38 | 83.0 / 82.9 | 907 |
| W2560-Q8_0 | 1.741 / 2.212 | 1.741 / 2.193 | 8.66 / 16.23 | 83.4 / 83.0 | 914 |
| W2560-Q5_K_M | 1.728 / 2.145 | 1.724 / 2.134 | 0.67 / 3.93 | 83.2 / 82.9 | 905 |
| W2560-Q4_K_M | 1.632 / 2.034 | 1.595 / 1.999 | 0.07 / 1.51 | 82.4 / 82.5 | 886 |
| W3072-Q8_0 | 1.922 / 2.438 | 1.893 / 2.384 | 15.10 / 25.15 | 83.7 / 83.4 | 889 |
| W3072-Q5_K_M | 1.895 / 2.267 | 1.839 / 2.259 | 1.39 / 5.85 | 83.1 / 82.9 | 889 |
| W3072-Q4_K_M | 1.660 / 2.135 | 1.653 / 2.114 | 0.52 / 3.13 | 83.1 / 83.0 | 880 |

## Cache allocation sweep [V]

The columns show the nominal space granted to the worker group. Each entry gives mean MBM MiB per decoded token at short / long context. MBM includes all memory traffic attributed to the group.

| Draft | 6 MiB | 12 MiB | 24 MiB | 48 MiB | 84 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 59.42 / 70.24 | 56.36 / 67.44 | 44.20 / 55.68 | 18.61 / 29.83 | 1.00 / 4.21 |
| L12-Q5_K_M | 43.06 / 53.86 | 39.62 / 50.60 | 26.75 / 38.44 | 4.07 / 13.30 | 0.01 / 0.35 |
| L12-Q4_K_M | 39.21 / 50.06 | 35.47 / 46.51 | 22.35 / 34.17 | 3.40 / 10.91 | 0.01 / 0.37 |
| L18-Q8_0 | 78.82 / 95.03 | 77.33 / 92.94 | 65.45 / 82.03 | 38.60 / 56.08 | 5.48 / 18.48 |
| L18-Q5_K_M | 56.31 / 72.51 | 53.66 / 69.86 | 42.06 / 58.53 | 13.86 / 32.19 | 0.05 / 3.35 |
| L18-Q4_K_M | 50.76 / 66.86 | 47.90 / 64.17 | 35.73 / 52.49 | 9.48 / 26.17 | 0.07 / 2.38 |
| W2560-Q8_0 | 78.91 / 89.79 | 76.35 / 87.33 | 65.04 / 76.12 | 38.63 / 50.44 | 8.66 / 16.23 |
| W2560-Q5_K_M | 56.05 / 66.96 | 52.98 / 63.96 | 41.02 / 52.30 | 16.38 / 27.19 | 0.67 / 3.93 |
| W2560-Q4_K_M | 50.37 / 61.20 | 47.22 / 58.20 | 34.83 / 46.35 | 10.55 / 21.17 | 0.07 / 1.51 |
| W3072-Q8_0 | 88.59 / 99.52 | 86.23 / 97.21 | 75.27 / 86.37 | 48.75 / 60.73 | 15.10 / 25.15 |
| W3072-Q5_K_M | 62.58 / 73.48 | 59.85 / 70.90 | 48.19 / 59.41 | 21.38 / 33.21 | 1.39 / 5.85 |
| W3072-Q4_K_M | 55.96 / 66.81 | 53.03 / 64.01 | 41.11 / 52.44 | 15.72 / 26.79 | 0.52 / 3.13 |

## Timing by phase [V]

The first request per fresh process always uses the short trace. Each value is a mean across five loads at 14 ways. The worker does no filesystem cache flush.

| Draft | First prefill ms | First decode ms/token | Warm prefill ms, short / long |
| --- | ---: | ---: | ---: |
| L12-Q8_0 | 47.47 | 1.704 | 35.09 / 574.27 |
| L12-Q5_K_M | 45.08 | 1.600 | 30.03 / 519.93 |
| L12-Q4_K_M | 34.79 | 1.492 | 29.30 / 509.23 |
| L18-Q8_0 | 67.21 | 1.864 | 51.85 / 852.32 |
| L18-Q5_K_M | 52.59 | 1.926 | 44.50 / 775.11 |
| L18-Q4_K_M | 54.17 | 1.799 | 45.85 / 764.71 |
| W2560-Q8_0 | 56.99 | 1.856 | 47.62 / 714.07 |
| W2560-Q5_K_M | 48.22 | 1.774 | 39.16 / 612.50 |
| W2560-Q4_K_M | 53.94 | 1.626 | 40.52 / 617.83 |
| W3072-Q8_0 | 59.81 | 2.022 | 54.96 / 781.31 |
| W3072-Q5_K_M | 59.34 | 1.825 | 45.55 / 660.68 |
| W3072-Q4_K_M | 53.71 | 1.694 | 43.16 / 654.84 |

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
| L12-Q5_K_M | L12-Q8_0 | 1.018 [0.986, 1.059] | 0.986 [0.968, 1.010] | -0.312 [-0.990, 0.365] |
| L12-Q4_K_M | L12-Q8_0 | 0.974 [0.929, 1.049] | 0.944 [0.922, 0.968] | -0.573 [-1.250, 0.156] |
| L18-Q5_K_M | L18-Q8_0 | 0.991 [0.951, 1.033] | 0.978 [0.959, 1.007] | -0.208 [-0.729, 0.312] |
| L18-Q4_K_M | L18-Q8_0 | 0.907 [0.869, 0.942] | 0.911 [0.895, 0.925] | -0.938 [-1.667, -0.156] |
| W2560-Q5_K_M | W2560-Q8_0 | 0.993 [0.986, 0.999] | 0.969 [0.944, 0.990] | -0.469 [-1.198, 0.260] |
| W2560-Q4_K_M | W2560-Q8_0 | 0.938 [0.910, 0.972] | 0.919 [0.906, 0.938] | -1.458 [-2.188, -0.729] |
| W3072-Q5_K_M | W3072-Q8_0 | 0.986 [0.938, 1.048] | 0.930 [0.884, 0.959] | 0.000 [-0.625, 0.625] |
| W3072-Q4_K_M | W3072-Q8_0 | 0.864 [0.846, 0.881] | 0.876 [0.824, 0.926] | -0.469 [-1.198, 0.312] |

## Width at fixed format [V]

| Candidate | Baseline | Short latency ratio | Long latency ratio | Agreement change |
| --- | ---: | ---: | ---: | ---: |
| W2560-Q8_0 | L12-Q8_0 | 1.120 [1.105, 1.134] | 1.111 [1.091, 1.136] | 0.625 [-1.406, 2.865] |
| W2560-Q5_K_M | L12-Q5_K_M | 1.092 [1.048, 1.118] | 1.093 [1.085, 1.101] | 0.469 [-1.458, 2.552] |
| W2560-Q4_K_M | L12-Q4_K_M | 1.078 [1.032, 1.121] | 1.082 [1.070, 1.100] | -0.260 [-2.083, 1.615] |
| W3072-Q8_0 | L12-Q8_0 | 1.237 [1.198, 1.276] | 1.224 [1.177, 1.298] | -0.677 [-2.500, 1.094] |
| W3072-Q5_K_M | L12-Q5_K_M | 1.198 [1.114, 1.287] | 1.155 [1.127, 1.182] | -0.365 [-2.396, 1.667] |
| W3072-Q4_K_M | L12-Q4_K_M | 1.096 [1.016, 1.151] | 1.136 [1.097, 1.183] | -0.573 [-2.604, 1.510] |

## Similar parameter count across architectures [V]

Width 2,560 retains 12 layers and 71.84M learned weights outside the input embeddings. The 18-layer control retains width 1,536 and 71.06M. Their training microbatch sizes differ.

| Candidate | Baseline | Short latency ratio | Long latency ratio | Agreement change |
| --- | ---: | ---: | ---: | ---: |
| W2560-Q8_0 | L18-Q8_0 | 0.913 [0.877, 0.947] | 0.867 [0.848, 0.890] | -0.573 [-2.397, 1.199] |
| W2560-Q5_K_M | L18-Q5_K_M | 0.914 [0.903, 0.926] | 0.859 [0.834, 0.874] | -0.833 [-2.500, 0.833] |
| W2560-Q4_K_M | L18-Q4_K_M | 0.944 [0.913, 0.981] | 0.875 [0.854, 0.896] | -1.094 [-2.865, 0.521] |

## Lower precision in exchange for width [V]

These comparisons change both width and numerical format. They cannot identify the effect of either change in isolation.

| Candidate | Baseline | Short latency ratio | Long latency ratio | Agreement change |
| --- | ---: | ---: | ---: | ---: |
| W2560-Q5_K_M | L12-Q8_0 | 1.112 [1.097, 1.127] | 1.077 [1.061, 1.097] | 0.156 [-1.771, 2.292] |
| W2560-Q4_K_M | L12-Q8_0 | 1.051 [1.007, 1.096] | 1.022 [0.991, 1.053] | -0.833 [-2.656, 1.042] |
| W3072-Q5_K_M | L12-Q8_0 | 1.220 [1.168, 1.272] | 1.138 [1.123, 1.151] | -0.677 [-2.552, 1.250] |
| W3072-Q4_K_M | L12-Q8_0 | 1.068 [1.047, 1.092] | 1.073 [1.054, 1.094] | -1.146 [-3.021, 0.781] |

## Allocation and estimated active bytes [V, E]

Stored GGUF tensor bytes and parameter counts outside input embeddings exclude file headers. Active bytes estimate one embedding row, weights and the integer lookup. Short / long pairs show observed whole-group occupancy at 14 ways.

| Draft | Learned weights except input | Stored MiB | Active MiB [E] | Group LLC MiB |
| --- | ---: | ---: | ---: | ---: |
| L12-Q8_0 | 52968960 | 133.12 | 54.30 | 82.87 / 82.63 |
| L12-Q5_K_M | 52968960 | 89.14 | 38.13 | 83.03 / 82.27 |
| L12-Q4_K_M | 52968960 | 76.16 | 34.43 | 82.86 / 81.88 |
| L18-Q8_0 | 71064576 | 151.48 | 72.65 | 83.33 / 83.25 |
| L18-Q5_K_M | 71064576 | 101.35 | 50.34 | 82.68 / 82.39 |
| L18-Q4_K_M | 71064576 | 86.52 | 44.79 | 83.03 / 82.90 |
| W2560-Q8_0 | 71843328 | 152.25 | 73.42 | 83.44 / 83.00 |
| W2560-Q5_K_M | 71843328 | 101.91 | 50.91 | 83.16 / 82.86 |
| W2560-Q4_K_M | 71843328 | 87.06 | 45.33 | 82.42 / 82.52 |
| W3072-Q8_0 | 81280512 | 161.81 | 82.98 | 83.66 / 83.41 |
| W3072-Q5_K_M | 81280512 | 108.30 | 57.29 | 83.12 / 82.88 |
| W3072-Q4_K_M | 81280512 | 92.51 | 50.78 | 83.10 / 82.98 |
