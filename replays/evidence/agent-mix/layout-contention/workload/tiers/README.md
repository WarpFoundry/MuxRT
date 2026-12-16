# Choosing BF16 projection caches across two resident models

One RTX 5060 Ti, 16 GiB. Both Qwen3-4B and Qwen3-0.6B use their
original BF16 checkpoints. This measures MuxRT deployment choices
with both models resident and sequential batches, without an external
engine. Each time window includes two sets for 4B and one for 0.6B.
A set contains one 512-token prompt with four outputs followed by two
batches of two four-token prompts with 32 outputs each. The same counts
weight the local calibration. One warm-up of each batch shape per model
precedes three measured windows per launch. Launch order is uncalibrated,
calibrated, calibrated, uncalibrated.

The fixture holds free memory at 13400 MiB for both resolution and launch.
Subtracting 128 MiB reserve and fixed peaks of 8584 and 1887 MiB leaves
2801 MiB for upgrades. The default 18-layer gate cache costs 1296 MiB,
the 36-layer cache 2592 MiB, and the small model's row cache 636 MiB.
A second plugin descriptor also offers 30 layers for 2160 MiB. Only the
base layout and one upgrade per model can contribute to a combination.
The test enumerates feasible combinations independently of the host.

Run on an idle 16 GiB SM120 card with the native Qwen3 plugin installed.
For the second run use a separate installation with
`"bf16_gate_cache_layers": [18, 30, 36]` in the Qwen3 descriptor before
import. Keep the other model settings unchanged.

```sh
python tests/plugins/native_layout_workload.py "$BIN" "$LARGE" "$SMALL" --all-tiers
```

The compressed reports store per-batch microseconds in client elapsed,
service through first output for every request, and remaining service order.
The table uses the median of six window sums per configuration. Per-model
medians need not sum to the median of the full window.

| Report | Calibration used | 4B gate layers | 0.6B row cache | 4B ms | 0.6B ms | Combined ms |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| multitier | no | 18 | yes | 2819.1 | 248.3 | 3070.9 |
| multitier | yes | 36 | no | 2683.6 | 285.8 | 2970.8 |
| balanced | no | 30 | yes | 2731.3 | 250.3 | 2980.4 |
| balanced | yes | 36 | no | 2681.7 | 283.2 | 2964.9 |

The first report exercised joint selection before the uncontended fast
path was added. The second used revision `47df55a7`. In both reports,
the first upgrades fit together, so the previous round-based allocator
would have chosen the same combination as the uncalibrated control.
The four output hashes agreed across both reports.

With the default plugin, joint allocation reduced combined elapsed time
by 3.26% while the small model took 15.09% longer. With the extra tier,
the corresponding changes were 0.52% less and 13.12% longer. Individual
combined windows overlap in the second report. The measured objective
is aggregate completion time. It provides no per-model latency guarantee.
The 30-layer descriptor is an experiment and does not change defaults.

## Optional completion target

Revision `c21534c5` used the 30-layer descriptor above and compared
two calibrated allocations on the same GPU. Reproduce with the same
command plus `--small-target-us 120000`. The [report](target.json.gz)
contains both calibrations for the small model. The 4B measurements
are shared. Only the small model's two-request batch has a target.
The resolver minimizes weighted batch overrun before total time.
The 120 ms value is a fixture input chosen between the previously
observed cached and uncached medians. It is not a product default.

| Calibration | Gate layers | Row cache | Small paired client median / max ms | Over 120 ms | 4B window ms | Combined window ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Completion time alone | 36 | no | 130.27 / 131.61 | 12/12 | 2684.41 | 2969.69 |
| With target | 30 | yes | 113.14 / 114.88 | 0/12 | 2737.45 | 2989.13 |

The targeting metric uses service time, whose paired batch median fell
from 128.46 to 111.62 ms. Client times above include transport. The
combined window took 0.65% longer and the 4B portion took 1.98% longer.
The four output hashes matched the earlier reports. Enumerating all
fitting combinations with either small-model calibration held constant
gave the same two decisions when toggling the target. There were six
windows per policy in ABBA order. These observations cover this workload
and provide no guarantee for concurrent arrivals or tail latency.
