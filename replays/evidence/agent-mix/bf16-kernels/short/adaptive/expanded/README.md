# BF16 projections through 256 rows on RTX 5060 Ti

The optional CUDA 13 build with CUTLASS 4.5.0 tests each exact row
count independently. For down projections through 128 rows the candidate
remains 64 × 32 × 32. Other eligible products try 64 × 64 × 32.
The [CUDA fixture](../../../../../../benchmarks/native_stock/bf16_short.cu)
checked 225 lengths, three synthetic seeds and nine projection shapes.
All 6075 products matched full-reduction cuBLAS bit for bit and left
the guard row intact. The worker also checks one live layer for each
eligible site and length before alternating timed launches.

## Four-way Qwen3-4B short answers

We reran the [two-way panel](../README.md#qwen3-4b-short-answers-at-width-two)
with four concurrent requests. Each burst combines four 46-token
prompts into 184 projection rows. Each fresh process warmed up with one
burst and measured eight. All used the same unpruned BF16 checkpoint,
full reductions, BF16 KV, four 1024-token slots, greedy sampling,
64 generated tokens per request, no prefix reuse and no speculation.
Both MuxRT builds used projection-cache-36, with 5252 MiB of additional
resident views over the native base. Equal KV budgets do not imply
equal resident memory use.

| Run | Input tok/s | Subsequent tok/s | Mean TTFT ms | Correct |
|---|---:|---:|---:|---:|
| Standard | 5141.54 | 236.97 | 35.77 | 28 |
| Adaptive | 5196.47 | 237.23 | 35.39 | 28 |
| vLLM 0.35.0 | 3890.29 | 191.92 | 41.20 | 27 |
| vLLM 0.35.0 | 4399.77 | 192.47 | 40.12 | 27 |
| Adaptive | 5176.82 | 236.85 | 35.53 | 28 |
| Standard | 5111.88 | 237.01 | 35.98 | 28 |

The client counts input tokens through delivery of the last first token.
Eight and two early vLLM decode tokens were excluded from subsequent
throughput. Neither native build produced early tokens. The optional
build gained 1.07% and 1.27% input throughput over standard MuxRT.
Decode changed by +0.11% and −0.07%. Both native builds retained all
2048 IDs across orders, including every vLLM success and one more on
sort/2. This small, previously studied regression does not establish
general quality parity. The difference from vLLM measures the whole
service, including scheduling and first-token delivery.

## Smaller models and first-use cost

On these models the optional build also tunes QKV, attention output
and gate/up projections. Each process saw 20 single-request lengths.
For the 17 eligible lengths from 32 through 256 the table sums time to
one token in milliseconds. First use takes one observation per length
after service startup. Warm takes the median of nine more observations
per length. A and B are standard and optional builds from 3af5cc2f.
Each process also ran longer continuations and pairs. All 1000 token
IDs per process matched within each model, including first-use outputs.

| Model | Samples | A | B | B | A | Time saved by B |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | First use | 109.825 | 109.800 | 111.473 | 104.406 | +0.02%, −6.77% |
| Qwen3-0.6B | Warm | 105.835 | 97.120 | 102.665 | 103.282 | +8.24%, +0.60% |
| SmolLM2-1.7B-Instruct | First use | 258.788 | 270.427 | 268.162 | 255.459 | −4.50%, −4.97% |
| SmolLM2-1.7B-Instruct | Warm | 256.819 | 240.381 | 243.807 | 255.420 | +6.40%, +4.55% |

Unseen lengths incur verification and timing work. These sums give
each length equal weight. The 0.6B model had several slower warm
lengths in the second pair. The 208- and 224-row cases improved in
both pairs. There is no general latency guarantee. The optional build
is best evaluated on repeated lengths representative of the deployment.

## Reproduction

Use the [build commands](../../README.md#reproduction) with the current
checkout. Set E to this directory and T to replays/benchmarks/native_stock.
The earlier four-way baseline used the standard worker from ec9dedcc.

```sh
python "$T/short_tasks.py" "$E/four" "$BF" --width 4 --require-gains
python "$T/short_tasks.py" "$out/fresh" "$BF" --width 4 --stock "$CLI" --tile "$out/bin/muxrt" --require-gains
for model in "$Q06" "$SM"; do
    name=$(basename "$model")
    gzip -dc "$E/$name.json.gz" > "$out/verify.json"
    python "$T/short_projection.py" "$out/verify.json" --extended
    python "$T/short_projection.py" "$out/$name.json" --model "$model" --extended --stock "$CLI" --tile "$out/bin/muxrt"
done
```
