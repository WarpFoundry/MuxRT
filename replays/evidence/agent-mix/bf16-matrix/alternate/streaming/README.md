# Streaming packed loads for BF16 prefill

## First output on the single-copy profile

Compare 5ee0b87d with 911d196f. The short CUTLASS candidates stream
packed words and the rectangular tile uses four warps. Measurements
include restoration and delivery to the client. Follow the same
[SmolLM2 replay](../panels/README.md#single-copy-restoration) on RTX
5060 Ti, including the 4600 MiB budget and warmup. Each mean covers
24 bursts. Extra prefill views are disabled.

| Width × tokens | Old ms | New ms | Latency reduction |
|---|---:|---:|---:|
| 1 × 96 | 17.726 | 17.179 | +3.08% |
| 1 × 160 | 24.321 | 23.465 | +3.52% |
| 1 × 224 | 28.615 | 27.193 | +4.97% |
| 1 × 288 | 29.692 | 29.094 | +2.02% |
| 1 × 263 | 29.353 | 28.866 | +1.66% |
| 1 × 320 | 32.981 | 33.160 | -0.54% |
| 1 × 352 | 36.265 | 35.696 | +1.57% |
| 1 × 384 | 36.903 | 36.893 | +0.03% |
| 1 × 448 | 43.155 | 43.448 | -0.68% |
| 1 × 512 | 47.345 | 47.573 | -0.48% |
| 4 × 72 | 29.914 | 29.504 | +1.37% |
| 4 × 80 | 33.423 | 33.526 | -0.31% |

All 216 first tokens per run matched. Both sampled peaks were 3790 MiB.
Eight means fell, four increased by less than 0.7%. This test includes
repeated prompts and excludes initial calibration.

## CPU storage inspection

On the Core Ultra 7 265K, time a fresh process for
`worker --inspect CHECKPOINT plugin.json` in old/new/new/old order
with the local checkpoints already in the filesystem cache. Old is
5ee0b87d. New shares the packed format with the encoder and specializes
the CPU scan by lane count. Compare the full JSON results for equality.

| BF16 checkpoint | Old seconds | New seconds | Predicted packed bytes |
|---|---|---|---:|
| Qwen3-0.6B | 0.251, 0.255 | 0.201, 0.205 | 669952384 |
| SmolLM2-1.7B-Instruct | 0.705, 0.712 | 0.547, 0.545 | 2449288320 |

The inspection results were identical. The wall times include process
startup and parsing. They exclude upload and inference. The small sample
provides a local diagnostic only.

## Two launch orders with optional views

The inspection and service runs used a development build of ea01059f
before replacing the literal 256 in the decode tile count with the
constant of the same value. The CLI is from 181632e1. Worker hashes
are in the reports. The final build was separately tested against the
CPU reference on Qwen3-0.6B. Repeat the
[automatic placement replay](../panels/README.md#optional-cache-under-automatic-placement)
with identical settings. Both native orders chose prefill-attention-19.

| Order | Isolated input tok/s, native vs vLLM | Gain % [paired 95% interval] | Stream decode tok/s, native vs vLLM | Gain % [paired 95% interval] |
|---|---:|---:|---:|---:|
| vLLM first | 9400.85 / 9009.15 | 4.35 [0.67, 8.98] | 536.41 / 437.58 | 22.58 [21.81, 23.56] |
| Native first | 9243.79 / 9021.65 | 2.46 [−0.94, 6.51] | 529.98 / 436.76 | 21.34 [20.69, 22.09] |

The common budget was 4600 MiB. Peak process-group samples were 4398
MiB native and 4552 MiB vLLM at 20 ms intervals. Input includes first
delivery of all four rows on one-token requests. Mean first-token
latency in 64-token streams was 27.74 vs 27.77 ms then 28.15 vs 27.71 ms.
Both engines answered the same 21/32 questions correctly. One token
differed on add/1 before EOS. All 32 isolated and 2048 streamed native
tokens per order matched the prior native replay. This small panel
cannot establish general accuracy parity. The input target remains open
in both orders. The command below should exit 1.

```sh
T=replays/benchmarks/native_stock
R=replays/evidence/agent-mix/bf16-matrix/alternate/streaming/views
python "$T/check_client_burst.py" "$R" "$HOME/models/SmolLM2-1.7B-Instruct" bf16 \
  --engine-target --isolate-first --budget-mib 4600 --seed 93624173 \
  --sequence-profile extensions/dense-cuda/plain/plugin.json
```
