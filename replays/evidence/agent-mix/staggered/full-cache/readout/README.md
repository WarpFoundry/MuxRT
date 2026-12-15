# Terminal work in chunked Qwen3-4B prefill

CUDA worker 6e9f6655 uses the existing per-request logits flag. When
neither row emits a token, the last layer stops after appending rotary
keys and values. When one row emits, only that row runs the vocabulary
projection. Decode graph capture still covers every row. The scheduler,
cache format and model files are unchanged.

## Request cap of 64

On one RTX 5060 Ti we alternated the [previous worker](../README.md)
and the new worker in A/B/B/A order within each precision and workload.
Each process warmed up once and ran five trials. Each cell below is the
median time to first token in milliseconds for a 960-token prompt.
It spans 15 turns, with 14 intermediate cache commits. Solo runs have
one request. Mixed runs start the prompt 110 ms into a 48-token response.

| Precision | Workload | Previous 1 | New 1 | New 2 | Previous 2 |
|---|---|---:|---:|---:|---:|
| BF16 | Solo | 322.251 | 314.991 | 314.747 | 322.133 |
| BF16 | Mixed | 372.90 | 372.54 | 373.55 | 373.64 |
| NVFP4 | Solo | 124.024 | 121.010 | 120.789 | 123.806 |
| NVFP4 | Mixed | 149.94 | 149.18 | 148.18 | 149.23 |

Averaging the two medians per worker gives a 2.3% BF16 and 2.4% NVFP4
latency reduction for standalone chunked prefill. The mixed path still
needs the last layer for decode. Its differences are small and we draw
no speed conclusion from them. Every timed sequence matched the previous
worker within its precision and workload. A standalone prompt fitting in
one turn would have no intermediate work to skip.

## Default mixed policy

The current worker ran with mixed execution enabled and no request cap.
The archived vLLM 0.35.0 default uses the same GPU, checkpoint hashes
within each precision, BF16 KV, 16-token pages and 288 MiB KV budget.
Both use greedy decoding without pruning, prefix reuse or speculation.
The [parent protocol](../README.md) measures MuxRT worker completions
and vLLM asynchronous output packets. Input rate includes admission delay
and divides 960 by incoming TTFT. Decode measures the ongoing request.

| Precision | Engine | Input tok/s | Ongoing tok/s | Incoming TTFT ms |
|---|---|---:|---:|---:|
| BF16 | vLLM | 4691.85 | 42.17 | 204.61 |
| BF16 | MuxRT | 5266.19 | 47.98 | 182.29 |
| NVFP4 | vLLM | 16718.04 | 106.32 | 57.42 |
| NVFP4 | MuxRT | 18733.17 | 117.93 | 51.25 |

All timing tokens matched default vLLM. Quality answers matched the
previous MuxRT worker through the first stop on 64 BF16, 64 NVFP4
and 64 [independent NVFP4](../../rms-oracle/holdout/README.md) cases.
Fixed-length generation continued past that stop. Three original NVFP4
tails and one independent tail changed. All BF16 streams were identical.

The original short and lookup scores remain 28/32 and 26/32 for BF16,
24/32 and 4/32 for NVFP4. Independent NVFP4 scores remain 24/32 and
14/32. The [additional vLLM controls](../../nvfp4-reductions/README.md)
still solve individual items missed by NVFP4. Strict parity remains open.

## Reproduction

Use the [parent environment](../../README.md) with one GPU process at a time.
For each worker and checkpoint run the following commands. Use
`--staggered --mixed --slice-ms 0` alone for the default timing panel
and append `--quality` or `--holdout` for the answer panels.

```bash
T=replays/benchmarks/native_stock
python3 "$T/prefill_slice.py" "$MODEL" "$BIN" solo.json --solo --chunk 64 --slice-ms 0
python3 "$T/prefill_slice.py" "$MODEL" "$BIN" mixed.json --staggered --mixed --chunk 64 --slice-ms 0
python3 "$T/check_readout.py" bf16 "$BF"
python3 "$T/check_readout.py" nvfp4 "$FP"
```

The checker reads the archived gzip receipts. Each arm directory holds
`<mode>-solo.json.gz` and `<mode>-timing-final.json.gz`. This directory
holds the default timing and quality runs. The second NVFP4 answer panel
is under `holdout/`.
