# Stable BF16 row projections across active widths

The previous [paired implementation](../opening/README.md) reproduced
earlier outputs but Qwen3-0.6B still produced two different continuations
for two 64-token prompts depending on concurrency. The first differing
output indices were 49 and 24, counting from zero.

On RTX 5060 Ti with CUDA 13 the same deterministic BF16 matrix inputs
produced different results when varying only the active rows. Each
[probe](shape.txt) compares the prefix of a 512-row product against
each width from 2 through 511. With 4 MiB of workspace the attention
output and down projections for the small grouped-query model differed
at 29 and 48 widths respectively. Disallowing reduced-precision
reduction alone did not resolve the problem. With zero workspace all
4080 comparisons were bitwise equal. This test covers the opening
range on this device and library. Other cuBLAS builds can choose
different algorithms.

The dense worker requests zero workspace only for full BF16 row-cache
profiles, including when their optional encoded weights are absent.
The CUDA GEMM wrapper sets this on its own handle. Inspection and the
fixed-pool reservation both drop 4 MiB. The single- and two-request
64-token prefill rates fell 3.5% and 4.8% on Qwen3-0.6B. The three-
and four-request rates rose 2.1% and 5.0%. SmolLM2 changes at these
widths were −2.2%, −3.1%, +21.2% and +9.1%. These are single-order
measurements against the previous MuxRT build.

All 24 unique prompts per model generated the same 64 tokens on
every repetition in the [matrix](../README.md). Both changed Qwen3
responses now match their previous multi-request outputs. SmolLM2
retained every token. In the separate 11-length expansion replay,
both orders matched for each model. Mean time to first token across
four rows can still increase even as the last row starts earlier.

## Independent quality check

The shared-client four-request Qwen3-0.6B run used seed 408024, original
BF16 weights, full reductions, BF16 KV, greedy sampling, 1024-token
contexts and no pruning, speculation or prefix reuse. The previous
worker and both new runs returned identical 4096 IDs. MuxRT solved
23/64 and vLLM 0.35.0 solved 24/64 in both orders. Both vLLM runs
answered lookup/7 correctly (908), both native runs gave 228. This
remains a failed acceptance check. Client prefill gains were 11.06%
and 12.42%. Decode gains were 6.74% and 6.21%.

## Reproduction

Use the parent matrix environment and the current and previous
(4954b422) installations. The projection test uses CUDA 13 and the
same cuBLAS headers and runtime as the installed worker.

```sh
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix
nvcc -std=c++17 --default-stream per-thread -arch=sm_120 -O3 \
    -Isrc/plugins/devices/cuda/native/include -I"$MUXRT_CUBLAS_ROOT/include" \
    "$T/bf16_row_reductions.cu" -ldl -o "$OUT/reductions"
"$OUT/reductions"
for model in "$Q06" "$SM"; do
    python "$T/bf16_matrix.py" "$model" "$OUT/$(basename "$model")-muxrt.json" --binary "$CLI"
    gzip -dc "$E/stable/$(basename "$model").json.gz" > "$OUT/open.json"
    python "$T/shared_opening.py" "$OUT/open.json"
done
python "$T/check_bf16_stability.py" "$E" "$Q06" "$SM"
python tests/plugins/native_layout_contention.py "$CLI" "$Q4" "$Q06"
python "$T/client_burst.py" "$Q06" "$OUT/previous.json" --stream --binary "$PREVIOUS"
for tag in bf16-muxrt bf16-vllm bf16-reverse-vllm bf16-reverse-muxrt; do
    opts=()
    if [[ $tag == *muxrt ]]; then opts=(--binary "$CLI"); fi
    python "$T/client_burst.py" "$Q06" "$OUT/$tag.json" --stream "${opts[@]}"
done
# Expected to return 1 for the archived lookup/7 loss.
python "$T/check_client_burst.py" "$E/stable/quality" "$Q06" bf16 --stream
```
