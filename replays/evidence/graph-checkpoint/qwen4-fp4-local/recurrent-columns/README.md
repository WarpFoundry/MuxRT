# FP32 recurrent state across a causal span

Each CUDA lane owns one column of the recurrent matrix. It loads all
128 FP32 entries before the first row, updates its private column in
causal order and writes it back after the last row. Column ownership,
matrix layout and the model's persistent memory grant stay unchanged.
The compiler can spill private entries. The timing below measures the
compiled worker including any spills.

Unrolling alone changed the fused multiply-add selected by the compiler.
That candidate failed the state comparison. The worker now rounds the
key times correction to FP32 before adding it to the state times decay
with one fused multiply-add. The prediction and readout loops retain
the original channel order. Run `bash extensions/mixed-moe/check-kv.sh`
to compare all BF16 outputs and all 524,288 FP32 state entries with a
frozen single-row implementation after each span of 128, 64, 32, 16
and 8 through 1 rows.

## RTX 5060 Ti service measurements

The two workers use the same [preload plan](../dynamic-preload/preload.json)
and the same nine Qwen4 FP4 shards. Each cell shows base / state. The base
binary matches the previous preload run. Pooled medians use ten measured
requests per length and worker, excluding warmups. Decode covers the
15 intervals after the first token.

| Input tokens | Device prefill ms | Client TTFT ms | Decode tokens/s |
|---:|---:|---:|---:|
| 16 | 76.29 / 71.35 | 76.65 / 71.73 | 63.33 / 66.35 |
| 128 | 309.28 / 288.24 | 310.39 / 289.50 | 64.64 / 63.24 |
| 512 | 1056.92 / 1001.60 | 1057.44 / 1002.04 | 63.67 / 63.94 |

Both passes reduced median TTFT at each length. Decode changed direction
between passes at every length. The 128-token pooled rate fell by 2.2%.
Startup remains costly with preloading. First responses including startup
took 78 and 43 seconds for base, 70 and 43 seconds for state.

## Separate CUPTI captures

| Input tokens | Recurrent calls | Recurrent prefill ms | All prefill kernels ms | Recurrent decode ms |
|---:|---:|---:|---:|---:|
| 16 | 30 | 2.82 / 0.95 | 45.98 / 44.18 | 5.29 / 3.98 |
| 128 | 30 | 21.85 / 7.97 | 235.75 / 222.51 | 5.30 / 3.99 |
| 512 | 120 | 87.97 / 32.04 | 926.13 / 872.41 | 5.31 / 3.99 |

Each trace contains one measured request per length. Decode includes
450 recurrent launches per request. Kernel sums exclude gaps and transfers.

## Reproduction

Build the mixed-moe worker from bb77bd9a and this revision. Follow the
[preload protocol](../dynamic-preload/#reproduction) with preloading on
for both workers in order base1, state1, state2, base2. For the separate
traces run [q4-speed](../../../../benchmarks/decoder_panel/q4-speed/)
in muxrt mode at round 0 with the CUPTI collector and memory tracing
enabled. Run its device command with the worker trace and 4096, then
use [waves.sh](../exact-products/waves.sh) to aggregate kernel times.

Run `bash check.sh` here to validate the recorded worker and plan digests,
telemetry, kernel totals, prompt IDs, generated IDs and scores against the
archived MuxRT records. GPU identifiers are normalized. The five scored
resume cases cover lengths 16, 128, 512, 513 and 1,009. The [Flare
comparison](../gb206-replay/) remains separate.

All 180 untraced requests and 18 trace requests reproduced archived IDs
and token scores. The new worker matched the A16 answer on each of 768
questions, scoring 245/384 and 248/384. This preserves the 20 misses
against answers correct in both independent Flare runs. The original
checkpoint manifest passed before testing and after both panels.
