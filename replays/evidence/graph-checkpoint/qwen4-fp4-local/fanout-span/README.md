# Two-tile dispatch for shared projections

The [earlier standalone path](../known-strides/) reuses a decoded
weight pair across 16 rows. This test extends it to the wide targets of
a projection group. The activation pass is shared. Each eligible target
gets its own grid, increasing launch count when multiple targets qualify.
Each output uses the original 128 column chains, FMA order and reduction
tree. No matrix instruction replaces an accumulation.

Use the 16-row grid only for complete pairs of tiles at 128 or more
rows, when every wide target supports aligned paired loads. Specialize
MXFP8 with 2,048 input columns and BF16 with 8,192. Other groups retain
the earlier dispatch. Narrow targets, decode, weight storage, placement,
KV precision and the workspace grant stay unchanged.

## Measurement

One RTX 5060 Ti with the original Qwen4 FP4-Local checkpoint and
[host input cache plan](../input-cache/inputs.json). Four new native
processes in order wide1, control1, control2, wide2. Each uses the same
[90 requests](../restore-counts/). Pair by run number and position.
Changing and repeated groups have five measured prompts per length per
process. The development subset has 24 requests per process.

The [summary](paired.json) measures the native first step and subsequent
15 decode steps. These measurements include host work and exclude the
service transport. They do not establish speed or accuracy parity with
Flare. The 16-token and decode dispatches are unchanged, so timing shifts
there provide an indication of run-to-run variation.

| Prompt | First step ms, control / wide | Median paired change ms | Faster | Decode tokens/s, control / wide |
|---|---:|---:|---:|---:|
| Changing 16 | 61.63 / 59.14 | −0.79 | 8/10 | 72.08 / 72.11 |
| Changing 128 | 204.62 / 201.39 | −2.03 | 8/10 | 69.60 / 69.42 |
| Changing 512 | 606.55 / 599.62 | −5.91 | 10/10 | 67.17 / 67.32 |
| Repeated 16 | 29.81 / 29.75 | −0.09 | 6/10 | 75.86 / 76.00 |
| Repeated 128 | 146.31 / 145.03 | −1.21 | 10/10 | 73.12 / 73.28 |
| Repeated 512 | 591.41 / 582.29 | −9.18 | 10/10 | 67.31 / 67.63 |
| Development subset | 488.96 / 482.52 | −8.79 | 34/48 | — |

## Checks

All 360 requests reproduced the [original records](../expert-retention/)
for token IDs, winning scores, expert loads, cache hits, host restores
and expert bytes. The [expert test](check.log) compares grid outputs
against separate launches and checks the dispatch boundary at 112,
128 and 136 rows. The four-target check now includes a long aligned
span and an eight-row tail.

The final stream also matched the [control digest](full.sha) over all
1,080 FP32 vocabulary rows from the 90 requests. This checks the
complete score vectors on this schedule only.

The timing executable used literal batch and stride constants. The
final source names those constants and adds a comment. CUDA disassembly
of both stream builds matched on all function labels and instructions.
CPU compilation overlapped part of the process setup in this series.
Treat small differences as provisional.

Run `bash check.sh` for the archived comparison. For a new capture,
set CUDA_HOME, provide nlohmann/json on the compiler include path and
use the original layout and frozen development inputs on SM120a.

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash replay.sh "$MODEL" "$LAYOUT" "$DEVELOPMENT"
```
