# Qwen3-4B NVFP4 mixed decode on the RTX 5060 Ti

The CUDA model plugin owns this choice. The public scheduler protocol,
KV page ownership and projection launches are unchanged. The model
sends the singleton through its decode rotary kernel, runs span attention
on the other contiguous rows and reuses the consumed query buffer for
eight split partials. The singleton writes directly to its own output
slot, including the compact final layer. KV-only tails retain the
original append for all rows.

## Same-checkpoint results

The [paired protocol](../../README.md) checks 16 staggered pairs
against solo generation. Timing is a separate five-pair fixture with
matched tokens against the archived vLLM 0.35.0 runs. Each cell gives
MuxRT and vLLM rates in tokens/s. BF16 uses full reductions. Neither
precision adds pruning or speculative decoding.

| Precision | Default different / 32 | Mixed different / 32 | Incoming prefill | Ongoing decode |
|---|---:|---:|---:|---:|
| BF16 | 0 | 1 | 5173.86 / 4654.39 | 47.92 / 42.19 |
| NVFP4 | 0 | 0 | 18933.04 / 16718.04 | 117.66 / 106.32 |

BF16 retained all previous generation streams, including its mixed
difference at index 14. NVFP4 fixed the previous peer difference.
The earlier mixed worker reached 19666.09 / 118.14 on the same NVFP4
fixture. The reduction in measured prefill throughput relative to
that worker accompanies improved token agreement. These are local
runs without a confidence interval.

## Reproduction

Use the parent environment. BIN is the original math-preview CLI.
The reverse worker swaps the model inputs only for mixed singleton
turns and restores the original result order before returning.

```bash
T=replays/benchmarks/native_stock
d=$(mktemp -d)
mkdir -p "$d/bin" "$d/default" "$d/holdout"
cp "$BIN" "$d/bin/muxrt"
sh extensions/dense-cuda/build.sh "$d/plugins"
for mode in bf16 nvfp4; do
    model="$BF"
    if [ "$mode" = nvfp4 ]; then model="$FP"; fi
    python3 "$T/prefill_slice.py" "$model" "$d/bin/muxrt" "$d/default/$mode.json" --peers --slice-ms 0
    python3 "$T/prefill_slice.py" "$model" "$d/bin/muxrt" "$d/$mode.json" --peers --mixed --slice-ms 0
    python3 "$T/prefill_slice.py" "$model" "$d/bin/muxrt" "$d/$mode-timing-final.json" --staggered --mixed --slice-ms 0
done
for panel in quality holdout; do
    out="$d"
    if [ "$panel" = holdout ]; then out="$d/holdout"; fi
    python3 "$T/prefill_slice.py" "$FP" "$d/bin/muxrt" "$out/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 "--$panel"
done
python3 "$T/peer_reverse.py" "$BIN" "$d/reverse"
python3 "$T/prefill_slice.py" "$FP" "$d/reverse/bin/muxrt" "$d/nvfp4-reverse.json" --peers --mixed --slice-ms 0
python3 "$T/check_mixed_native.py" "$BF" "$FP"
```

The reversed NVFP4 run also matched all 2,048 tokens, with 21 shared
prefill and 522 paired decode steps. The checker exits nonzero for the
remaining six NVFP4 misses across the two quality panels. Neither panel
changed any stream from the release control.

The mixed-preview archive passed the CUDA capability smoke test and
both offline recipe checks with LD_LIBRARY_PATH unset. The packaged
worker differs from the benchmark worker by four characters of a
compiler temporary filename. Both objcopy -O binary images have SHA-256
`75ff31b072eccf25b88c605e9897f65e704ac448f6f049384d608af3829ec132`.
