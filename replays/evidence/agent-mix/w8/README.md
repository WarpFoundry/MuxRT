# Qwen3-4B row-scaled INT8 on a shared CUDA device

This internal comparison uses the same 0.2.0-rc15 Linux binary and
plugins (48e9da15, archive SHA-256
`6f5bb7c396b63da864446b13ce22e912a009b56a3648741645a3c02ce0bd0355`)
on an RTX 5060 Ti 16 GiB. Only the Qwen3-4B checkpoint changes. The
[layout](../../../../extensions/dense-cuda/README.md#qwen3-weight-layout)
is specific to this plugin. The external test fixture uses the same
three shards as BF16. Per projection row its F32 scale is the maximum
absolute value divided by 127 with a floor of 1e-20, and codes are
rounded to nearest even. Embedding and normalization tensors are unchanged.
The dual traces contain SHA-256 digests for both checkpoint releases.

## Output validation

Each isolated run warms the first prompt, generates 64 greedy tokens
on each of 16 fixed inputs, then answers ten short questions. BF16
matched all 16 archived BF16 sequences. W8 matched five. Both answered
10/10 short questions correctly. The long generations have no task
accuracy score here. This small check cannot establish quality parity.
Mixed runs check every token against the corresponding isolated run.
The separate CPU FP64 test matched eight CUDA-generated tokens on both
six-token and 18-token inputs for Qwen3-0.6B and Qwen3-4B W8.

## Qwen3-4B and Whisper-tiny

Both arms used cooperative handoff and the default 256-token prompt
limit. Each trial used 16 sequential chat requests and 45 speech arrivals
at 300 ms intervals starting at 225 ms. A 13.5 s injection window keeps
the last arrival within active generation for both arms. This window
differs from earlier 18 s tests. Run order was BF16, W8, W8, BF16.
All transcripts had zero word errors. Speech P99 is the maximum of 90
samples per arm. Throughput includes prefill and client overhead.
Peak memory sums sampled NVML process usage in the warmed service.

| Checkpoint | Isolated tok/s | Mixed tok/s (mean) | Peak MiB | Speech P99 ms |
|---|---:|---:|---:|---:|
| BF16 | 45.81 | 44.04 | 8996 | 46.90 |
| W8 | 68.08 | 64.14 | 5508 | 43.29 |

The mixed workload gained 45.6% in chat throughput and used 38.8% less
peak GPU memory. These measurements compare different weight precisions
within MuxRT. External equal-quality performance remains unverified.

## Four resident models

One W8 run followed by one BF16 run used five six-second cycles of the
[grouped stress schedule](../README.md) each. Both validated 10 chat
requests, 100 speech transcriptions, 50 SmolLM2 decisions and 5 SD 1.5
images. The latter two outputs matched across arms. Peak memory here
includes startup. Only speech has 100 observations. The other latency
columns are maxima, all measured from planned arrival.

| Checkpoint | Peak MiB | Speech P99 ms | Decision ms | Chat ms | Image ms | Requests/s |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 12394 | 81.70 | 104.18 | 4318.50 | 5696.57 | 5.450 |
| W8 | 8906 | 72.89 | 101.86 | 3943.02 | 5060.08 | 5.507 |

Peak GPU memory fell by 28.1%. The arrival schedule limits the measured
completion rate. The 1.0% difference cannot establish a throughput gain
at saturation. Further repetitions are needed to estimate latency variance.

## Reproduction

Use the [dual environment](../dual/README.md) with the rc15 binary and
the [four-model reference inputs](../README.md). Set `BF16` and `W8`
to two model roots containing the respective Qwen3-4B directories and
identical copies or links for the other three models. Set `NOISE` to
the directory containing `0-initial.npy`. Prepare two fresh dual catalogs
under `$WORK/{bf16,w8}/catalog.json` with the corresponding Qwen3 and
Whisper packages, both prewarmed.

```bash
T=replays/benchmarks/native_stock
export MUXRT_LOCAL_STORAGE=reference MUXRT_COOPERATIVE_YIELD=1
for mode in w8 bf16; do
    root=$BF16
    if [[ $mode == w8 ]]; then root=$W8; fi
    python3 "$T/dense_precision.py" "$BIN" "$root/Qwen3-4B" "$WORK/$mode-iso.json"
done
for trial in bf161 w81 w82 bf162; do
    mode=${trial%?}
    python3 "$T/dual.py" native "$BIN" "$WORK/$mode/catalog.json" "$BF16" "$JFK" - - - \
        "$WORK/$trial.json" --period 300 --window-ms 13500 --isolated "$WORK/$mode-iso.json"
done
for mode in w8 bf16; do
    root=$BF16
    if [[ $mode == w8 ]]; then root=$W8; fi
    python3 "$T/agent_mix.py" "$BIN" "$root" "$JFK" "$NOISE" "$WORK/four-$mode" \
        "$WORK/four-$mode.json" --cycles 5 --stress --modes grouped --isolated "$WORK/$mode-iso.json"
done
gzip -n "$WORK"/{bf16,w8}{-iso,1,2}.json "$WORK"/four-{bf16,w8}.json
python3 "$T/check_precision.py" "$WORK"
```

To audit the committed data without running the GPU tests, run
`python3 replays/benchmarks/native_stock/check_precision.py replays/evidence/agent-mix/w8`
from the repository root and compare with [summary.json](summary.json).
