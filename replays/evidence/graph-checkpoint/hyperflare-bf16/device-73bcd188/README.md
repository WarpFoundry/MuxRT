# Installed device timings and sampled memory · 24 December 2026

We used the [same installed packages and export settings](../installed-73bcd188/)
on one RTX 5060 Ti (16 GiB). Runtime archive, wheel, host, worker and all
six checkpoint file sets matched the previous SHA-256 records.
0.8B used the base residency budget. 2B and 4B used default residency.

Times are CUDA stream intervals in milliseconds for prefill through
logits readout, excluding host sampling. Each median uses eight timed prompts after
two warmups per length. The last column shows the largest worker memory
reading from a separate pass sampled with nvidia-smi every 10 ms.
Short peaks may fall between readings. This test measures one generated
token per request and excludes service latency and sustained decoding.

| Qwen3.5 | Import | 16 tokens | 128 tokens | 512 tokens | Sampled MiB |
|---|---|---:|---:|---:|---:|
| 0.8B | Torch Export | 4.240 | 5.436 | 15.032 | 1520 |
| 0.8B | ONNX | 4.238 | 5.436 | 15.034 | 1520 |
| 2B | Torch Export | 9.687 | 11.317 | 35.259 | 5552 |
| 2B | ONNX | 9.691 | 11.318 | 35.263 | 5552 |
| 4B | Torch Export | 23.008 | 27.726 | 81.934 | 13170 |
| 4B | ONNX | 22.997 | 27.755 | 81.999 | 13170 |

Each import returned the same 30 first tokens with profiling off, timing
enabled and memory sampled separately. All 360 comparisons with the two
archived service rounds matched. The service captures used 5ea78f6a for
0.8B and 2B and 73bcd188 for 4B. This checks first tokens on timing inputs
only. It does not resolve the answer losses on MMLU-Pro.

Run `bash check.sh` to recompute medians, validate memory summaries and
compare token IDs. To collect new records, follow the [installation and
export procedure](../installed-73bcd188/), set HOST to the installed binary,
and run from this directory with PAIRS pointing to the export parent.

```bash
export MUXRT_LOCAL_STORAGE=reference
for n in 0.8 2 4; do
    opts=()
    if [[ $n == 0.8 ]]; then opts=(--base-only); fi
    for k in pt2 onnx; do
        bash ../../../../benchmarks/decoder_panel/device.sh --sample-memory "${opts[@]}" \
            "$HOST" "$PAIRS/pair$n/$k" ../../hyperflare-baseline/samples.json
    done
done
```
