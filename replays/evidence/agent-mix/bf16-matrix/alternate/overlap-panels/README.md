# Overlapping BF16 weight restoration with projection

One RTX 5060 Ti, CUDA 13, driver 595.112.07, SmolLM2-1.7B-Instruct
original BF16 weights, full reduction, BF16 KV and four 1024-token
slots. The same native-chat host at 11249256 loaded dense workers
built with CUTLASS and FlashInfer activation headers. All comparisons
use seed 20261228 from the [previous run](../packed-mha/sglang/README.md).
This is a regression workload. It contains eight measured four-request
bursts, each with 263 total input tokens. One-output probes alternate
with 64-token streams. The client excludes startup and warmup. Input
throughput measures the time until the last isolated first token.
Decode counts tokens delivered after all streams have started.

## Native comparisons

Each directory contains A, B, B, A in chronological order. Each pair of
builds starts with separate empty timing caches and reuses them on the
second launch. A is 3218bfb1. As in the [panel replay](../wave-panels/README.md#reproduction),
we enabled single-copy BF16, a 256-row view probe and a 1352 MiB view
ceiling in both disposable installations. Each process resolved
`prefill-measured-256-1352mib` under 5328 MiB. A given ceiling does not
force identical internal placement of individual matrices. Measured
view savings can also change with the kernel choices.

| B implementation | Input gain | Decode gain | Overall gain | Peak A / B MiB |
|---|---:|---:|---:|---:|
| Eager two-stream prototype | −1.70% | −0.89% | −0.90% | 5134 / 5134 |
| Two-stream CUDA graph, 274d4371 | +10.84% | −0.10% | +0.44% | 5134 / 5134 |

Each ABBA check verified all output IDs and the configured layout.
The eager prototype issued individual waits and launches at every panel.
We discarded that implementation. Its client reports remain for comparison.
The graph worker replays the dependencies as a unit and changes the
packed matrix address between layers without rebinding the graph.
In the graph comparison A ran at 10074.67 and 10156.45 prompt tokens/s,
B at 11202.36 and 11222.29. The comparison does not establish a decode
improvement. Peaks were sampled at 20 ms intervals and may miss transients.

## Stock descriptors against SGLang

A separate installation retained the original descriptors. One
four-request batch (seed 94724631) calibrated the deployment before
either order. The five total durations in microseconds were 612795,
505067, 502994, 501147 and 502792. With 2% completion slack the
resolver chose the 1352 MiB measured layout, with first outputs at
23424 us. Both processes resolved this choice from the same cache.
SGLang 1.0.0 used FlashInfer attention. Neither engine used prefix
reuse, pruning, quantization or speculation. The budget was 5328 MiB.

| First engine | Input gain | Decode gain | Overall gain | Mean streaming TTFT ms, native / reference |
|---|---:|---:|---:|---:|
| SGLang | +22.25% | +18.16% | +18.30% | 23.07 / 25.73 |
| MuxRT | +26.62% | +16.88% | +17.17% | 23.26 / 25.75 |

Both orders met the point-estimate thresholds, including when removing
any one paired burst. The sampled peaks were 5134 MiB native and 5328
MiB reference. The engines generated identical token IDs on all streams
and solved the same 16 of 32 tasks. This one checkpoint and previously
seen panel cannot establish accuracy or performance on other workloads.

## Reproduction

Build each native worker via `extensions/dense-cuda/build.sh` with
CUDA 13, CUTLASS and FlashInfer headers. For the graph ABBA,
apply the disposable descriptor settings above. Run
`client_burst.py "$MODEL" "$OUT/$tag.json" "${opts[@]}" --binary "$BIN"`
with tags a, b, c, d and BIN pointing to A, B, B, A respectively.
Set MUXRT_CACHE to a separate folder per build. For the external
comparison follow the [stock procedure](../paired-release/README.md#selection-and-reproduction)
with unmodified plugin descriptors, SGLang and seed 20261228.
Audit the archived reports from the repository root with the original
checkpoint and matching GPU.

```bash
T=replays/benchmarks/native_stock
ep=replays/evidence/agent-mix/bf16-matrix/alternate/overlap-panels
MODEL="$HOME/models/SmolLM2-1.7B-Instruct"
PROFILE=extensions/dense-cuda/plain/plugin.json
opts=(--isolate-first --width 4 --budget-mib 5328 --seed 20261228 --sequence-profile "$PROFILE")
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
for part in eager graph; do
  python "$T/check_native_burst.py" "$ep/$part" "$MODEL" "$PROFILE" --budget 5328 --seed 20261228
done
python "$T/check_client_burst.py" "$ep/sglang" "$MODEL" bf16 --sglang \
  --completion-slack-pct 2 --check-order --engine-target "${opts[@]}"
```
