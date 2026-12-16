# Sharing the BF16 cache budget

The RTX 5060 Ti replay uses the [same workload](../README.md), two
resident BF16 models and identical requests. This compares three
MuxRT layouts. There is no external engine in this replay.

The default descriptor stays unchanged. For this replay the dense CUDA
plugin adds an optional 16-layer gate cache at 1152 MiB
alongside the original 18-layer and 36-layer options. The 0.6B row
cache costs 636 MiB. The host knows only the costs, device requirements
and timing reports. No model-specific rules entered the planner.

| Layout | Qwen3-4B | Qwen3-0.6B | Combined fixed peak MiB |
| --- | --- | --- | ---: |
| A | gate-cache-18 | base | 11767 |
| B | base | row-cache-28 | 11107 |
| C | gate-cache-16 | row-cache-28 | 12259 |

These peaks include 16 MiB of work space per model. Both base resident
allocations sum to 10439 MiB. With 12500 MiB free and a 128 MiB system
reserve, the peak limit is about 12372 MiB. The two original caches
together would require 12403 MiB.

To reproduce both earlier controls with the same new worker we resolved
A and B with only 12000 MiB free, in declaration order and with calibration
respectively. C used calibration with 12500 MiB free. We then launched
all six resolved snapshots with 12500 MiB free each, in A B C C B A
order. This isolates the cost of the selected layouts. Comparing B and C
does not measure the benefit of calibration alone. Every process warmed
both shapes on both models and ran three windows.

## Results

The [final replay](replay.json.gz) used worker SHA-256
`e3afe4e71a90718fbe887d8e426f72283b32843e65e910f06d0eda6208fabb66`.
All four response digests match the original two-layout replay.

| Mean summed time per window, ms | A | B | C |
| --- | ---: | ---: | ---: |
| Client duration | 3685.341 | 3429.689 | 3370.505 |
| Host through last first output | 295.286 | 296.946 | 294.193 |
| Host remaining interval | 3362.694 | 3111.877 | 3051.793 |
| 4B client duration | 1408.314 | 1463.059 | 1411.208 |
| 0.6B client duration | 2277.027 | 1966.630 | 1959.297 |

Compared with B, C improved fixed-work throughput by 1.76% and
reduced 4B client duration by 3.54%. Compared with A, C improved
throughput by 9.34% while 4B took 0.21% longer.

A [pilot](pilot.json.gz) with the same three layouts declared directly
in a trial worker showed only 0.11% more throughput for C over B.
The 4B duration fell 3.41%, but the smaller model took 2.39% longer
and the aggregate first-output interval grew 0.51%. In the final
replay those last two intervals fell 0.37% and 0.93%. The effect on
the small model and first output is inconsistent. Keep the extra
depth opt-in. These are service intervals on repeated synthetic
requests, not isolated kernel timings or an external engine comparison.

## Reproduction

Follow the [original setup](../../README.md) with the updated qk-norm
worker from 881fb721. In an isolated installation set
`"bf16_gate_cache_layers": [16, 18, 36]` in
`plugins/qk-norm/plugin.json` before import. The test compares all corresponding outputs in memory. The audit
also checks their digests against the earlier two-layout replay. Each
timing triple contains the client batch duration, host interval through
the last first output and remaining host interval in microseconds.

```sh
python tests/plugins/native_layout_workload.py "$CLI" "$BF" "$SMALL" > replay.json
python replays/benchmarks/native_stock/check_layout_sharing.py replay.json
```
