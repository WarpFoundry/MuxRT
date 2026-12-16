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
