# Short BF16 down projection on RTX 5060 Ti

The [CUPTI measurements](../README.md) motivated isolating the BF16
projections. We tried cuBLASLt heuristics and CUTLASS tiles on Qwen3-4B
matrix dimensions. Large projections showed little improvement. For the
9728 to 2560 projection at 64 rows the selected CUTLASS tile measured
146.7 µs against 177 µs for the existing GEMM in an exploratory synthetic
test. This led to a separate optional build and the service controls below.
These are tuning results on a single GPU.

## Numerical control

The [device check](../../../../benchmarks/native_stock/bf16_short.cu)
compares the selected tensor core kernel with the full-reduction
`Bf16Gemm` used by the worker. Three synthetic weight and activation
seeds at all widths from 32 to 128 produced 291 identical BF16 matrices.
The extra output row retained its sentinel in every case.

## One request at a time

[Raw trials](ab.json) compare the installed speech-window-preview worker
with the optional build using the same CLI. The client repeats or
truncates panel tokens to fix the input length. Each process first warms
each width. The table shows median client milliseconds to a one-token
response over nine inputs per size, in process order. Decrease columns
compare adjacent stock and tile runs. The run also checks 32-token
outputs at each width and 16-token outputs for five pairs. All 570
generated token IDs per process agreed. These inputs have no labels.

| Tokens | Stock | Tile | Tile | Stock | Decrease 1 | Decrease 2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 19.574 | 19.554 | 19.741 | 19.570 | 0.10% | -0.87% |
| 31 | 22.040 | 22.142 | 22.096 | 21.940 | -0.46% | -0.71% |
| 32 | 22.048 | 20.834 | 21.055 | 22.063 | 5.51% | 4.57% |
| 48 | 23.584 | 22.353 | 22.512 | 23.525 | 5.22% | 4.31% |
| 64 | 23.388 | 22.364 | 22.461 | 23.696 | 4.38% | 5.21% |
| 65 | 26.023 | 25.424 | 25.392 | 26.087 | 2.30% | 2.66% |
| 96 | 26.481 | 25.948 | 25.948 | 26.720 | 2.01% | 2.89% |
| 128 | 27.108 | 26.416 | 26.438 | 27.183 | 2.55% | 2.74% |
| 129 | 34.447 | 34.316 | 34.457 | 34.597 | 0.38% | 0.41% |
| 256 | 44.507 | 44.686 | 44.713 | 44.582 | -0.40% | -0.29% |

All six measured widths inside the selected interval improved in both
orders. The four outside controls changed by less than 1%. The interval
was selected using preliminary tests. Intervening widths are covered by
the numerical check only.

## Reproduction

Follow the [streaming protocol](../../four/client/stream/README.md)
for the vLLM environment and BF16 checkpoint. Set CLI to the stock
executable. Set CUDA_HOME to the CUDA 13.0 toolkit, MUXRT_CUBLAS_ROOT to
the cuBLAS 13 package, and CUT to the CUTLASS 4.5.0 source root.
Provide nlohmann/json.hpp on the compiler include path. Use a fresh
output directory. Keep GPU workloads sequential.

```sh
T=replays/benchmarks/native_stock
out=$(mktemp -d)
export LD_LIBRARY_PATH="$MUXRT_CUBLAS_ROOT/lib:$LD_LIBRARY_PATH"
nvcc -std=c++17 --default-stream per-thread -arch=sm_120 -O3 \
    -I"$MUXRT_CUBLAS_ROOT/include" -I"$CUT/include" -I"$CUDA_HOME/include/cccl" \
    -Isrc/plugins/devices/cuda/native/include "$T/bf16_short.cu" -o "$out/verify"
"$out/verify"
mkdir "$out/bin" "$out/plugins"
cp "$CLI" "$(dirname "$CLI")/muxrt-cuda-probe" "$out/bin/"
cp "$(dirname "$CLI")/../plugins/default.json" "$out/plugins/"
MUXRT_CUTLASS_ROOT="$CUT" sh extensions/dense-cuda/build.sh "$out/plugins"
python "$T/short_projection.py" "$out/ab.json" --model "$BF" --stock "$CLI" --tile "$out/bin/muxrt"
```

Pass just the saved ab.json path to the same script to recheck ordering,
worker identity, full reductions, token equality and reported medians.

## Mixed regression

[Four fresh service runs](mixed) repeat the
[streaming protocol](../../four/client/stream/README.md) in both orders
on Qwen3-4B BF16 and vLLM 0.35.0. Each burst contains two short and two
long questions, alternating in submission order. Adjacent pairs have
515, 640, 812 or 933 tokens, outside the new projection range. This
checks the build on the existing workload. The comparison with vLLM
cannot attribute the speed difference to the new kernel.

| Order | Engine | Prefill tok/s | Decode tok/s | Delivered tok/s | Mean / P95 first token ms | Correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native first | MuxRT | 6096.57 | 194.01 | 166.58 | 174.08 / 283.25 | 56/64 |
| Native first | vLLM | 5774.38 | 187.17 | 160.49 | 237.46 / 296.39 | 54/64 |
| vLLM first | MuxRT | 6082.18 | 193.92 | 166.46 | 174.46 / 283.73 | 56/64 |
| vLLM first | vLLM | 5740.05 | 186.78 | 160.39 | 212.88 / 306.16 | 54/64 |

MuxRT retained every vLLM success in both orders and added lookup/3
and sort/2. Both MuxRT runs produced the same 4096 token IDs. Prefill
throughput was 5.58% and 5.96% higher, decode 3.65% and 3.82% higher.
These client rates include service overhead. The repeated inputs
are regression cases with known answers.

To reproduce use the linked streaming commands with the optional CLI
and the BF16 checkpoint. To audit the compressed archive locally run

```sh
e=replays/evidence/agent-mix/bf16-kernels/short
python "$T/check_client_burst.py" "$e/mixed" "$BF" bf16 --stream
```

## All 32 short tasks

The [separate replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/short_tasks.py)
retains every short question from the mixed panel in its original
relative order. Each group of four has lengths 52, 33, 61 and 38.
Adjacent pairs total 85 and 99 tokens, so both native openings are
eligible. All three services receive the same token IDs, 64 generated
tokens per question and identical groups. The two orders reuse the same
questions. The stock and tile processes use the same CLI, capacity,
full reductions and layout. Each service warms one group. We use the
same streaming phase boundaries as the mixed regression.

```sh
python "$T/short_tasks.py" "$out/tasks" "$BF" --stock "$CLI" --tile "$out/bin/muxrt"
python "$T/short_tasks.py" "$e/tasks" "$BF"
```

| Run | Worker | Prefill tok/s | Decode tok/s | Delivered tok/s | Correct |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Stock | 3474.95 | 198.04 | 193.14 | 28/32 |
| 1 | Tile | 3586.92 | 198.47 | 193.79 | 28/32 |
| 2 | vLLM | 3707.31 | 192.07 | 188.55 | 27/32 |
| 3 | vLLM | 4231.45 | 192.57 | 189.43 | 27/32 |
| 4 | Tile | 3562.94 | 198.12 | 193.41 | 28/32 |
| 5 | Stock | 3474.12 | 197.93 | 193.04 | 28/32 |

All four native runs preserved all 2048 token IDs. MuxRT retained the
vLLM successes and added sort/2 in both orders. The optional kernel
improved prefill by 3.22% and 2.56% relative to stock. Decode changed
by at most 0.22% between native builds.

**The short prefill target failed.** Relative to vLLM the tile build
was 3.25% and 15.80% slower on prefill, with 3.33% and 2.88% higher
decode rates. vLLM varied considerably across orders. Its six and one
early decode tokens are counted only in the delivered rate. The timings
do not establish why the runs differ. A controlled test of sharing the
four short prompts across matrix operations should precede any change
to the opening limit. The current two-span worker executes two passes
even if the dispatcher submits four requests together.
