# Width sweep, first acquisition

[V] The [protocol](../../width.md) describes the two width changes and the original B5/B6 controls. The [measurements](measurements.md) include all 2,700 records and the paired 95% intervals.

[V] Six physical cores, SMT off, performance governor, CPU-only teacher forcing. All 300 first requests and 2,400 warm requests have usable prefill and decode counter boundaries. All predicted ID lists were stable across repeats. The 30 natural prompts span six domains. Only 1,920 distinct prediction positions contribute to each agreement figure. The synthetic sequences are timing and cache probes.

[V] System swap reads increased by 20 pages, with no swap writes. Eight reads coincided with W3072 Q8_0 at one way on the long synthetic trace in repeat 2. Four coincided with W2560 Q8_0 at 14 ways on json-106 in repeat 3. The other eight occurred outside request boundaries. No swap counter changed during any of the 120 warm fixed-trace timings at 14 ways. Retain the entire sweep as development evidence and check the [repeat acquisition](../width-20261216T151542Z/notes.md) separately.

[V] At a nominal 84 MiB, mean group traffic for W2560 Q5_K_M was 0.67 and 3.93 MiB/token at short and long context. The corresponding values at Q8_0 were 8.66 and 16.23 MiB/token. At Q5_K_M the wider student took 11.2% and 7.7% longer than L12 Q8_0 for 905 versus 902 matches. The paired agreement change of +0.16 percentage points has a 95% interval of −1.77 to +2.29. The same-width Q8 comparison isolates precision. The L12 Q8 comparison changes width and precision together.

[U] Group traffic includes non-weight memory. Ascending way order confounds allocation and elapsed time. Occupancy is approximate, with some readings above nominal allocation. These measurements do not determine the percentage of draft weights resident, output quality, acceptance or end-to-end latency.
