# On-demand desktop inference and resident generation

2026-12-15, RTX 5060 Ti 16 GiB, driver 595.112.07, Linux x86-64, CUDA 13.
The workload starts with no engine running and completes 16 sequential
requests of 64 tokens each. Files, driver JIT and engine compilation caches
were already local. Median time fell 57.1% relative to vLLM in this scenario.
vLLM won every resident latency and throughput metric below.

| Engine | Session s | First 64 tokens from launch s | Resident 1 token ms | Resident 64 tokens ms | End-to-end tokens/s | Estimated decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| MuxRT before (one run) | 13.377 | 1.668 | 239.86 | 812.41 | 81.72 | 111.94 |
| MuxRT optimized | 6.493 | 1.186 | 89.09 | 362.50 | 180.26 | 231.33 |
| vLLM 0.35.0 | 15.153 | 11.716 | 8.31 | 229.06 | 279.58 | 285.69 |

The session advantage already existed before this change. Vectorized BF16
projections and parallel paged KV reads improved resident throughput 2.21×
over the previous native worker. The next bottleneck is prompt processing.
These numbers cover one GPU, one checkpoint and one concurrency level.

## Protocol

* Both engines used official Qwen3-0.6B BF16, weight SHA-256
  `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`,
  and [16 tokenized inputs](../dflash-decode/qwen3-4b/ar.jsonl.gz) from
  repeat zero (58–207 tokens). Greedy generation, fixed lengths, no draft,
  no prefix reuse, two session slots, context 1,024, one active request.
  MuxRT uses FP32 activations and KV. vLLM uses BF16, FlashAttention 2,
  CUDA graphs and 0.8 GPU memory utilization. Its logs showed cached AOT
  compilation and warned that optional FlashInfer binary packages were absent.
* The external controller starts timing before importing vLLM or launching
  MuxRT import, resolution and the persistent Rust SDK example. It stops
  on the last token array, excluding teardown, tokenization, rendering and
  controller initialization. Native timings include JSON pipe traffic.
  First response is session time minus requests 2–16, including loop overhead.
  This measures local engine startup with cached files, excluding installation.
* Each process then ran three paired repetitions per input with alternating
  order. Resident latencies are medians over 48 requests per length.
  The one-token probe includes request completion and approximates TTFT.
  Throughput is 3,072 divided by total resident 64-token request seconds.
  Estimated decode rate is 63 divided by the difference in mean request
  seconds. No streaming timestamps were collected.
* Run order was v1, old, a1, v2, a2, v3, a3. The table uses medians of
  the three a and three v runs. Session ranges were 6.49–6.71 and
  14.69–17.26 seconds respectively. Old used the worker from 6413e978.
  The candidate used 16 KV rows per tile. Commit 0066e401 also limits tile
  size for larger heads. A separate packaged worker check (release.json.gz)
  took 6.48 s and reproduced every token. Its timing is excluded from medians.

## Numerical checks

All 112 output arrays per native run matched the old worker exactly.
Across engines 12/16 full continuations matched, including all 64 tokens,
and 15/16 first tokens matched. At each of the four first divergences,
[an independent FP64 CPU forward](oracle.jsonl) chose the MuxRT token on
the common prefix. This checks numerical behavior only. It does not score
answer quality or validate the remaining suffix.

The archive also matched eight FP64 greedy tokens on each of Qwen3-0.6B,
Qwen3-4B and SmolLM2-135M-Instruct using the [checkpoint tests](../../../extensions/dense-cuda/README.md#verification).

## Reproduction from repository root

Python is used by the external controller and vLLM only. The comparison
environment used vLLM 0.35.0, torch 2.14.0 and transformers 5.25.1.
Use a local model directory named Qwen3-0.6B. Prime both engines before
measurement. Give each process exclusive use of the GPU during the runs.

```sh
bench=replays/benchmarks/native_stock
data=replays/evidence/native-stock
python3 "$bench/report.py" "$data"/*.json.gz
cargo build --release --locked -p muxrt --features native-chat --bin muxrt
cargo build --release --locked -p muxrt --no-default-features --example stream_input
work=$(mktemp -d)
export MUXRT_MODEL_PLUGINS="$work/plugins" MUXRT_CACHE="$work/cache"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
extensions/dense-cuda/build.sh "$MUXRT_MODEL_PLUGINS"
model="$HOME/models/Qwen3-0.6B"
for i in prime 1 2 3; do
    python3 "$bench/compare.py" vllm "$model" "$work/v$i.json"
    python3 "$bench/compare.py" native "$model" "$work/a$i.json"
done
python3 "$bench/report.py" "$work"/[av][123].json
g++ -std=c++17 -O3 -fopenmp extensions/dense-cuda/tests/reference.cpp -o "$work/oracle"
OMP_NUM_THREADS=8 python3 "$bench/oracle.py" "$work/oracle" "$model" \
    "$MUXRT_MODEL_PLUGINS/qk-norm/plugin.json" "$work/a1.json" "$work/v1.json"
```
