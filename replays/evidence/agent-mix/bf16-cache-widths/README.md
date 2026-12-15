# BF16 gate and up cache at both decode widths

The rc37 host ran the same SM120 worker built from 11a06205 in three
configurations on one RTX 5060 Ti. Each folder contains its installed
qk-norm descriptor. The benchmark records the descriptor SHA-256, worker
SHA-256 and imported device reservation. The extra read-only layout is
shared by both graphs. Increasing the cache trades memory for decode
speed without changing the original checkpoint, context or KV budget.

## Throughput

Rates are medians of three warm passes in tokens/s. Single requests
use 16 synthetic prompts of varying lengths. Paired chat admits eight
pairs from the standard fixture. The final panel admits the synthetic
prompts in eight pairs. Each request emits 64 greedy tokens, including
continuations after EOS. Prefill includes the first token. Decode counts
the remaining 63. No pruning, prefix reuse or speculation was enabled.

| Panel | Layers | Reserved MiB | Prefill | Gain vs vLLM | Decode | Gain vs vLLM |
|---|---:|---:|---:|---:|---:|---:|
| Single | vLLM | – | 5215.44 | – | 48.32 | – |
| Single | 0 | 8701 | 5459.80 | +4.69% | 49.46 | +2.36% |
| Single | 18 | 9997 | 5462.94 | +4.75% | 51.42 | +6.42% |
| Single | 36 | 11293 | 5465.81 | +4.80% | 53.75 | +11.25% |
| Paired chat | vLLM | – | 5435.62 | – | 96.41 | – |
| Paired chat | 0 | 8701 | 5515.80 | +1.48% | 96.78 | +0.38% |
| Paired chat | 18 | 9997 | 5533.92 | +1.81% | 100.99 | +4.75% |
| Paired chat | 36 | 11293 | 5517.82 | +1.51% | 105.81 | +9.75% |
| Paired mixed | vLLM | – | 5872.85 | – | 95.25 | – |
| Paired mixed | 36 | 11293 | 6015.98 | +2.44% | 104.61 | +9.83% |

Device reservations include model, workspace, cache and pool allowances.
They exclude 16 MiB of work budget. They are declared amounts, not
measurements of peak memory. The default omits the extra layout. The
half profile retains the first 18 layers, saving 1,296 MiB relative to
the complete profile. The new single-row kernel keeps the vector
reduction order and reads the same tiles as two-row tensor core decode.
Multi-token prefill still uses cuBLAS.

The single-request vLLM 0.35.0 control was measured again for this run.
Paired comparisons use the [previous vLLM controls](../bf16-pair-cache/README.md)
on the same card. All runs use the same BF16 Qwen3-4B files, a 1,024
token context and BF16 KV with 16-token pages. The mixed pairs use
[matched writable capacity](../length-pairs/README.md). Small differences
in prefill and uncached paired decode can be sensitive to measurement noise.

All timed continuations matched the reference. Synthetic lengths test
numerical agreement only. The previous paired quality panels have not
been rescored for this binary. CUDA tests also compare the cached
and uncached projections for fully packed, mixed and raw tiles with a
separate cancellation case for the single-row summation order.

## Reproduction

Build the [dense CUDA plugin](../../../../extensions/dense-cuda/README.md#optional-paired-bf16-projection-cache)
and copy the appropriate plugin.json to its installed qk-norm directory
before importing. The example assumes the CLI discovers the new plugin.
The local input directory is BF and the CLI path is MUXRT.

```sh
T=replays/benchmarks/native_stock
python "$T/length_panel.py" "$BF" > lengths.json
python "$T/phase_bench.py" native "$MUXRT" "$BF" single.json --single-panel lengths.json --audit-config --repeats 3
python "$T/phase_bench.py" native "$MUXRT" "$BF" group.json --pairs --audit-config --repeats 3
python "$T/phase_bench.py" native "$MUXRT" "$BF" mixed.json --pairs --pair-panel lengths.json --audit-config --repeats 3
python "$T/check_cache_widths.py"
```

The last command checks the archived runs. Single-request vLLM uses
`--vllm-block-size 16 --vllm-bf16-reduction observe --vllm-dtype bfloat16 --vllm-kv-mib 288`.
The archive omits lifecycle metadata containing device UUIDs.
