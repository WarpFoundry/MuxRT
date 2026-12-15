# Mixed attention isolation

Built on acd25b72 using the [same panel and vLLM controls](../README.md).
The attention probe sends the singleton through rotate_decode and
eight-way split attention, leaving the prompt alone in span attention.
Both share projection launches. The projection probe additionally
recomputes BF16 QKV and output for the singleton by GEMV.

| Precision | Probe | Different sequences / 32 | Incoming tokens/s | Ongoing tokens/s |
|---|---|---:|---:|---:|
| BF16 | Attention | 1 | 5126.21 | 47.86 |
| BF16 | Attention plus projection | 2 | 4956.04 | 47.54 |
| NVFP4 | Attention | 0 | 18998.24 | 118.15 |

All timing tokens matched their precision's vLLM control. BF16 still
diverged at index 14 for length 32. The second probe instead diverged
for lengths 8 and 16. Neither BF16 probe is a candidate for deployment.
The NVFP4 probe preserved all generated streams on both quality panels
relative to the previous release. It still missed four original and
two independent answers in the union of reference successes.

## Replay

Use this commit and the parent environment. The archived checker
returns failure for the outstanding mismatches and quality losses.

```bash
d=$(mktemp -d)
T=replays/benchmarks/native_stock
for arm in attention projection; do
    python3 "$T/peer_$arm.py" "$BIN" "$d/$arm"
    cli="$d/$arm/bin/muxrt"
    for mode in bf16 nvfp4; do
        model="$BF"
        if [ "$mode" = nvfp4 ]; then
            if [ "$arm" = projection ]; then continue; fi
            model="$FP"
        fi
        python3 "$T/prefill_slice.py" "$model" "$cli" "$d/$arm/$mode.json" --mixed --peers --slice-ms 0
        python3 "$T/prefill_slice.py" "$model" "$cli" "$d/$arm/$mode-timing-final.json" --mixed --staggered --slice-ms 0
    done
done
mkdir "$d/attention/holdout"
for panel in quality holdout; do
    out="$d/attention"
    if [ "$panel" = holdout ]; then out="$out/holdout"; fi
    python3 "$T/prefill_slice.py" "$FP" "$d/attention/bin/muxrt" "$out/nvfp4-quality-final.json" --mixed --staggered --slice-ms 0 "--$panel"
done
python3 "$T/check_peer_attention.py" "$BF" "$FP"
```
