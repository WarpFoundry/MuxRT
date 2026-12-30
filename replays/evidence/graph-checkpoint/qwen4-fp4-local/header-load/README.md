# Parsing large SafeTensors headers

In the local nlohmann JSON build the optional DOM callback parser
scans the containing object after each child object closes to remove
discarded values. A shard with 27,648 descriptors pays for hundreds
of millions of sibling visits even when the callback accepts everything.

The native reader checks decoded keys in a SAX pass with one set per
open object, then parses the same immutable string without callbacks.
The source is read once. Escaped names are checked after decoding.
Range, shape, alignment, coverage and file size checks are unchanged.
The load path still verifies the actual checkpoint files.

## Nine original shards

The native metadata probe ran at nice 19 on the same machine. Each row
sums nine constructor intervals. It excludes emitting the ordered
descriptors, model data transfer and inference. Earlier runs may warm
the operating system cache. Background build and service setup work
can affect individual durations.

| Run order | Header time, ms |
|---|---:|
| New 1 | 289.85 |
| Old 1 | 10,066.4 |
| Old 2 | 10,197.5 |
| New 2 | 271.86 |

Each TSV has shard ordinal, entry count, payload offset, payload length
and elapsed milliseconds. All four runs produced the same digest over
the ordered names, dtypes, shapes and byte ranges for 127,184 entries
and all nine payload boundaries. This measures metadata parsing only.

## Reproduction

Make nlohmann/json.hpp available to the C++17 compiler. From this folder
run `bash test.sh` to exercise duplicate keys at several nesting depths,
escaped names, malformed input, truncation, overlapping ranges, trailing
data and invalid tensor size. Run `bash replay.sh "$MODEL"` with the
original Qwen4 FP4 Local directory to compare against 60ba5d6b without
saving any payload or descriptor dumps.

## Service and full-score regression

For the isolated reader build (fast), use 60ba5d6b with just the new
SafeTensors header. For the combined build (final, repeat), use this
commit including [parallel sparse reads](../parallel-gather/). Follow
the [SM120a procedure](../native-fp4/#reproduction) for both deployments
using the same pinned inputs and execution plan. Use one fresh process
per run. Fast and final started with new deployments. Repeat used the
same combined deployment after the accuracy run. GPU IDs are normalized.

Each prompt cell gives median TTFT in ms and decode tokens/s.
First response includes startup and is measured in seconds.

| Run | First response | 16 | 128 | 512 |
|---|---:|---:|---:|---:|
| Fast | 55.03 | 71.41 / 72.81 | 250.12 / 69.42 | 833.01 / 68.00 |
| Final | 62.03 | 82.91 / 60.70 | 256.42 / 47.28 | 789.90 / 44.25 |
| Repeat | 25.40 | 62.81 / 65.53 | 243.65 / 69.41 | 791.11 / 67.83 |

On the two combined runs the median I/O stall for 512 tokens was
182.33 and 72.05 ms respectively. The decode variation remains
unexplained. Neither run is an alternating comparison against Flare.

Each run included five rounds, two warmups and one measured request
per length per round. All 135 requests matched the original generated
IDs and token scores. Cache state and I/O pressure varied. The timings
cannot establish a decode speedup or isolate the effect of the reader
on total cold startup time.

The combined worker also reproduced the original 768 answers and all
development logits. Resume with scores matched the uninterrupted
outputs across five lengths. Checkpoint hashes matched before and
after testing. Use `bash check.sh` here for the archived checks, and
the [native panel script](../native-fp4/panel.sh) to regenerate scores.
The 20 missed answers against the independent reference remain.
