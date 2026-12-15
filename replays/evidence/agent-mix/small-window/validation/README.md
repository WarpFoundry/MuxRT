# Qwen3-0.6B paired BF16 validation

Commit 507b8235 fixed a third input schedule before running either
engine. All 64 prompts are distinct from the two earlier panels.
The schedule uses the same four short tasks and warehouse template,
64 greedy tokens per request and a 110 ms arrival offset. We evaluated
c14e0df9 before inspecting the third panel. The later rounding probe
used its results for diagnosis, so those results are development
evidence. The next generalization test needs fresh problems.

## RTX 5060 Ti results

Use the [parent settings](../../README.md). Each pair starts with a
short prompt. Incoming prefill divides total long prompt tokens by
summed time from second arrival to first token. Ongoing decode divides
32 times 63 by summed first-to-last token time for the first requests.
The two phases include different host delivery costs in the two engines.
TTFT is mean second-request time to first token in ms. Quality is exact
answer agreement through the first stop on both requests. Each cell
lists MuxRT followed by stock vLLM 0.35.0.

| Panel | TTFT ms | Incoming tokens/s | Ongoing tokens/s | Correct / 64 |
|---|---:|---:|---:|---:|
| Original | 21.68 / 27.64 | 36715.92 / 28800.67 | 263.80 / 249.47 | 19 / 19 |
| Second | 18.66 / 24.23 | 36382.76 / 28027.70 | 272.05 / 254.61 | 21 / 20 |
| Third | 19.37 / 25.19 | 35062.64 / 26958.12 | 266.56 / 254.49 | 26 / 25 |

All correct vLLM answers were retained. Relative to c14e0df9, lookup/8
was lost on the second panel and lookup/20 and lookup/29 were gained
on the third. The checker fails on the historical loss. The aggregate
score masks low absolute lookup accuracy. Two serial repeats reached
25964.91 and 26075.95 prompt tokens/s, 298.06 and 304.97 decode tokens/s.
The corresponding stock results were 23605.74 and 23908.20, 277.76 and
277.50. The 4B checks use the earlier mixed panel in each precision.

## Arms

- **final** is the initial small-window worker. **round** is c14e0df9.
- **dual** shares the cached weight traversal between two independent
  decode rows, with separate sums and eight attention partitions per row.
  It retains the earlier RMSNorm order.
- **adaptive** uses the dual projection and four partitions at width two.
- **preweight** is the selected implementation. It changes the 1024-wide
  grouped RMSNorm to round before multiplying by the learned weight,
  following the native vLLM IR operation order. This does not establish
  the exact reduction tree selected at runtime.
- **down** uses preweight with the original GEMM for paired down only.
  This did not recover lookup/8.
- **vllm-nojit** is a diagnostic run that warned about unavailable
  FlashInfer compilation tools. The primary third-panel control was
  rerun with the CUDA compiler and ninja on PATH. Earlier controls
  are read from the parent archive.

## Replay

Use the parent CLI build with the current plugin as APP. Run the
GPU commands separately. The checker reads the pinned archives.
The CUDA test compares all four projection shapes against independent
CPU reductions and separate GPU launches, including exceptional tiles.

```bash
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
d=$(mktemp -d)
export VLLM_CACHE_ROOT="$d/cache"
"$VLLM_PY" "$T/staggered_vllm.py" "$S" "$d/vllm.json" --validation --full-reduction
for p in validation quality holdout; do
    python3 "$T/prefill_slice.py" "$S" "$APP/bin/muxrt" "$d/preweight-$p.json" --staggered "--$p" --slice-ms 0
done
for s in serial serial2; do
    python3 "$T/prefill_slice.py" "$S" "$APP/bin/muxrt" "$d/preweight-$s.json" --serial --slice-ms 0
done
for mode in bf16 nvfp4; do
    model="$BF"
    if [ "$mode" = nvfp4 ]; then model="$FP"; fi
    python3 "$T/prefill_slice.py" "$model" "$APP/bin/muxrt" "$d/$mode.json" --mixed --peers --slice-ms 0
done
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_120f -Isrc/plugins/devices/cuda/native/include tests/fixtures/native_pages/bf16_rows.cu -o "$d/rows"
"$d/rows"
python3 "$T/check_small_validation.py" "$S" "$BF" "$FP"
```
