# Fixed transfers in CUDA graphs

The CUDA backend from 9abcf877 runs on one RTX 5060 Ti 16 GB with the
release CLI from 0cec11e3. Dense plugins use the CUTLASS and FlashInfer
headers. The same executable, plugins and checkpoints serve both arms.
The experiment toggles `MUXRT_CUDA_GRAPH_TRANSFERS` between unset and 1.
The feature remains off by default.

## Reproduction

Install the Whisper and dense CUDA workers and point BIN to the native
CLI. WAV is the JFK sample checked by whisper_reference.py. Use one
idle GPU and the same Python environment as the streaming replay.

```sh
tools=replays/benchmarks/native_stock
nvcc -O3 -std=c++17 --default-stream per-thread -arch=native \
  -Isrc/plugins/devices/cuda/native/include "$tools/graph_transfer.cu" -o /tmp/transfer
taskset -c 3 /tmp/transfer
bash "$tools/graph_transfer.sh" "$BIN" "$HOME/models" "$WAV" /tmp/graph-results
python "$tools/check_graph_transfer.py" replays/evidence/graph-transfer
```

The [microbenchmark](transfer.txt) checks every result with alternating
launch order, discarding 1000 iterations and measuring 10000 per arm.
Columns give the input flag, number of 64-bit outputs, transfer mode,
median and 95th percentile in ns. Both arms launch a graph containing
one increment kernel. The input flag adds a changing four-byte value.
The bound path reduced median time by 308–513 ns. Its input-plus-output
95th percentile increased at all three widths.

## Service replay

Before and after mean separate and captured transfers. Start services
in before, after, after, before order. Pair the first two and last two
runs. Speech uses 64 timed requests per case after five warmups. Text
alternates single-token and 64-token bursts with four sessions and eight
measured groups per case. The first column of each pair gives the median
time until the last reply to a single-token burst. Decode throughput
counts the remaining 63 tokens on all four streams between the last
first-token arrival and the last completion of each burst. Peak samples
use a 20 ms interval.

| Model | Pair | One token ms before / after | Decode tok/s before / after | Peak MiB both |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 1 | 6.205 / 6.186 | 1210.332 / 1250.073 | 2542 |
| Qwen3-0.6B | 2 | 6.280 / 6.273 | 1225.574 / 1226.905 | 2542 |
| SmolLM2-1.7B-Instruct | 1 | 22.104 / 22.139 | 484.666 / 482.984 | 5902 |
| SmolLM2-1.7B-Instruct | 2 | 22.189 / 22.480 | 484.717 / 485.659 | 5902 |

| Whisper-tiny | Solo ms before / after | Pair ms before / after |
|---|---:|---:|
| 1 | 13.120 / 13.032 | 17.774 / 17.762 |
| 2 | 13.473 / 12.976 | 17.502 / 17.570 |

All recorded token sequences agreed within each panel. Whisper retained
zero word error on the full JFK sample and identical outputs on silence
and excerpts. Whisper also retained slot isolation in the
speech checks. The second Qwen3 gain was only 0.11%. SmolLM2 decode and
paired speech changed direction across orders. These internal comparisons
do not establish a consistent service speedup or an external baseline win.
