# Qwen3-4B BF16 projection cache on RTX 5060 Ti

The [kernel trace](../README.md) showed that weight products dominated
decode. The earlier SM120 full gate layout keeps the BF16 weights and
stores a lossless auxiliary representation for gate/up. The new
`projection-cache-36` offer also caches QKV, attention output and down.
The [worker description](../../../../../extensions/dense-cuda/README.md#qwen3-4b-bf16-decode-caches)
explains exceptional values and the FP32 reduction order. This change
costs 2660 MiB over `gate-cache-36` on this device. The scheduler may
select smaller layouts when the larger resident grant does not fit.

## Device experiment

We read the original BF16 tensors in layers 0, 7, 14, 21, 28 and 35
and cycled across the layers with fixed synthetic BF16 activations.
[CUDA event measurements](rows.txt) report the median of seven samples,
each averaging 48 launches. Columns give output rows, input channels,
simultaneous inputs, block threads (zero for the uncached control),
different BF16 elements, and microseconds per launch. All comparisons
were bit-identical. The single-row down path still uses cuBLAS and
is excluded. The times represent kernel execution. They cannot
establish physical DRAM bandwidth or cache hit rates.

| Four inputs | Control before / after µs | Selected µs | Threads |
| --- | ---: | ---: | ---: |
| QKV | 88.72 / 88.70 | 62.34 | 128 |
| Attention output | 75.82 / 75.78 | 42.14 | 128 |
| Down | 128.03 / 127.99 | 96.40 | 32 |

## Mixed client regression

[Raw runs](mixed) use the [original streaming definition](../../four/client/stream/README.md)
with the same 64 questions, four slots, 64 outputs per question, full
BF16 reductions, BF16 KV, greedy sampling, no pruning, no prefix reuse
and no speculation. Both engines hash the same checkpoint. We used
the shared-prefill-preview CLI with a rebuilt dense worker from
001eb397 and vLLM 0.35.0. The worker hash identifies this build.
The two process orders use the same prompts. These regression results
do not estimate held-out accuracy.

| Order | Engine | Prefill tok/s | Decode tok/s | Delivered tok/s | Mean / P95 first token ms | Correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native first | MuxRT | 6100.07 | 231.13 | 192.77 | 173.94 / 282.96 | 56/64 |
| Native first | vLLM | 5801.31 | 187.23 | 160.64 | 230.87 / 305.89 | 54/64 |
| vLLM first | MuxRT | 6095.68 | 231.62 | 193.08 | 174.04 / 283.55 | 56/64 |
| vLLM first | vLLM | 5684.16 | 186.69 | 160.18 | 205.32 / 305.88 | 54/64 |

Prefill gains were 5.15% and 7.24%. Decode gains were 23.45% and
24.07%. Delivered throughput increased by 20.00% and 20.54%. Both
MuxRT runs retained all vLLM successes and added lookup/3 and sort/2.
Both reproduced all 4096 generated IDs from the [earlier mixed runs](../short/README.md#mixed-regression).

## Layout-only control

[Four runs](ab.json.gz) use one imported checkpoint and the same worker.
We changed the selected layout and its corresponding residency grant in
the resolved plan. Gate needs 11468 MiB for four slots. Full needs
14128 MiB. Both have 16 MiB of work memory. Prompts are truncated to
at most 64 tokens. We warm each width and then time five groups per
width, 32 outputs per request. The metric counts outputs delivered after
all requests in a group have received a first token. All 1920 generated
IDs per run including warmups were equal across both orders. These
truncated cases have no answer labels.

| Width | Gate tok/s | Full tok/s | Full tok/s | Gate tok/s | Gain 1 | Gain 2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 54.32 | 57.85 | 57.13 | 54.10 | 6.50% | 5.59% |
| 2 | 106.94 | 122.41 | 121.62 | 106.55 | 14.47% | 14.15% |
| 3 | 155.34 | 181.37 | 179.80 | 154.59 | 16.76% | 16.30% |
| 4 | 198.26 | 238.76 | 236.92 | 197.58 | 20.43% | 19.91% |

## Reproduce

Use the environment from the linked streaming protocol. Set BF and FP
to the corresponding Qwen3-4B checkpoints. Use a fresh output directory.
CLI is the native executable with the rebuilt worker. The device
experiment reads local safetensors without modifying the checkpoint.
The two cache variants require a free SM120 device with enough
memory to admit the larger grant. The mixed replay uses the ordinary
streaming commands with the BF16 model only.

```sh
T=replays/benchmarks/native_stock
e=replays/evidence/agent-mix/bf16-kernels/projection-cache
out=$(mktemp -d)
nvcc -std=c++17 --default-stream per-thread -O3 -arch=sm_120 \
    -Isrc/plugins/devices/cuda/native/include "$T/projection_rows.cu" -o "$out/rows"
python "$T/projection_weights.py" "$BF" | "$out/rows"
python "$T/projection_cache.py" "$out/ab.json.gz" --binary "$CLI" --model "$BF"
python "$T/projection_cache.py" "$e/ab.json.gz"
python "$T/check_client_burst.py" "$e/mixed" "$BF" bf16 --stream
python tests/plugins/native_auto_layout.py "$CLI" "$BF" "$FP"
```

## Admission with two checkpoints

The [projection-preview package](layout.json) passed the release smoke
check with NVFP4 required. It was compiled separately from the worker
used for timing. The archived receipt includes its worker hash.
On two-slot imports the isolated BF16 plan received 13820 MiB and
the isolated NVFP4 plan 6272 MiB. When both were admitted on the
same GPU, the host chose gate-cache-18 (9864 MiB) and fp4-qkv
(4627 MiB) respectively. Work grants were 16 MiB each. Each pair of
requests generated the same IDs as its isolated control, including
the second pass after switching between checkpoints. This checks
layout fallback within each format. It does not compare BF16 accuracy
with NVFP4 accuracy.

## Short prompts with the shared opening policy

The [32 short questions](../short/shared/README.md) are the short
subset of the mixed panel regrouped into bursts of four. This control
uses the default build without CUTLASS headers for both native workers.
The earlier worker at eeb53728 uses gate-cache-36 and the new worker
uses projection-cache-36. Both apply the same shared opening rule.
The stock and tile filenames in [these trials](tasks) label the baseline
and candidate respectively. Each worker ran twice in opposite orders.

| Service | Prefill tok/s | Decode tok/s | Delivered tok/s | Mean / P95 first token ms | Correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate | 5154.07 | 199.11 | 196.72 | 35.69 / 36.35 | 28/32 |
| Full | 5152.37 | 236.90 | 232.84 | 35.69 / 36.13 | 28/32 |
| vLLM | 3563.66 | 191.49 | 187.99 | 44.58 / 61.47 | 27/32 |
| vLLM | 3950.12 | 192.43 | 189.04 | 43.76 / 65.38 | 27/32 |
| Full | 5204.15 | 237.37 | 233.36 | 35.34 / 36.15 | 28/32 |
| Gate | 5190.05 | 198.12 | 195.81 | 35.43 / 36.36 | 28/32 |

Full versus gate improved decode by 18.98% and 19.81% with prefill
changes of −0.03% and +0.27%. The four native runs returned identical
2048-token sequences. Full versus vLLM improved prefill by 44.58% and
31.75% and decode by 23.71% and 23.35%, retaining all baseline successes
and adding sort/2. For a fresh comparison set OLD to the previous CLI
and CLI to the same CLI with the new worker and matching release label.
For an archive check only the second command is needed.

```sh
python "$T/short_tasks.py" "$out/tasks" "$BF" --stock "$OLD" --tile "$CLI" --projection-cache
python "$T/short_tasks.py" "$e/tasks" "$BF" --projection-cache
```

The [row kernel fixture](../../../../../tests/fixtures/native_pages/bf16_rows.cu)
also checked the seven supported test shapes against CPU FP32
reductions, both encodable and exceptional tiles, and one through
four simultaneous inputs.

```sh
nvcc -O3 --default-stream per-thread -std=c++17 -arch=sm_120 \
    -Isrc/plugins/devices/cuda/native/include tests/fixtures/native_pages/bf16_rows.cu -o "$out/testrows"
"$out/testrows"
```
