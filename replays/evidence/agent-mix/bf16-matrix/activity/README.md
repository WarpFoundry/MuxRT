# BF16 streaming activity on RTX 5060 Ti

Qwen3-4B ran on MuxRT 0.1.0 with projection-cache-36 and vLLM 0.35.0.
Both used the original unpruned checkpoint, BF16 weights, BF16 KV, full
reductions, greedy decoding, four 1024-token slots, no prefix reuse and
no speculation. Extra resident weight layouts differ. Each shape warmed
up once and measured two bursts of 17 outputs per row on document prefixes.
CUPTI ran on MuxRT then vLLM. Separate controls reversed the order with
injection disabled. These are short diagnostic samples. Four of 20 control
continuations and five of 20 traced continuations differed between engines.
There are no answer labels here.

## Client observations without tracing

All values are milliseconds. First ends at delivery of the last first
token. Step divides remaining elapsed time by tokens delivered after
that boundary and multiplies by width. A step is a throughput equivalent.
It can span different internal batch sizes. For vLLM at four rows of
512 tokens, four of 128 subsequent tokens arrived before the boundary
in the controls. MuxRT had none. The first window can include decode.

| Rows × input | First MuxRT | First vLLM | Step MuxRT | Step vLLM |
|---|---:|---:|---:|---:|
| 1 × 128 | 27.02 | 30.11 | 17.33 | 20.56 |
| 1 × 512 | 80.50 | 86.42 | 17.35 | 20.73 |
| 4 × 128 | 81.78 | 93.15 | 16.79 | 21.42 |
| 4 × 512 | 320.57 | 344.25 | 17.54 | 22.21 |

## GPU activity at four rows of 512

| Engine and window | Traced ms | Kernel union ms | Copy or set only ms | Uncovered ms |
|---|---:|---:|---:|---:|
| MuxRT first | 321.084 | 317.929 | 0.004 | 3.152 |
| vLLM first | 333.100 | 329.867 | 0.003 | 3.230 |
| MuxRT step | 17.823 | 16.992 | 0.001 | 0.830 |
| vLLM step | 21.629 | 21.471 | 0.003 | 0.155 |

The CUTLASS BF16 64×64 GEMM symbol summed to 291.116 ms in MuxRT
and 295.588 ms in vLLM during first delivery. The MuxRT cached
2560 × 19456 gate/up product accounted for 7.038 ms per step.
Prioritize measuring sustained matrix throughput and weight read
capacity for these shapes before changing cache allocations. The
driver restricts performance counters. These times cannot establish
tensor core utilization or DRAM traffic. Explicit copies exclude
loads inside kernels. Uncovered time includes gaps and client work.

The checker clips intervals at the delivery boundary. Kernel intervals
crossing it contribute time to each side. Kernel time takes precedence
over copy/set time on overlap. Copy bytes count at the start of a copy.
Top symbols sum durations and may include overlap. Tracing overhead and
service scheduling can vary between runs.

## Replay

Use the [CUDA 13 environment](../../bf16-kernels/README.md) with the
installed CLI and local BF16 directory. The final command checks the
archived streams against local model hashes, GPU identity and schedule.

```sh
T=replays/benchmarks/native_stock
out=$(mktemp -d)
mkdir "$out/plain"
export LD_LIBRARY_PATH="$LIB/lib:$LD_LIBRARY_PATH"
g++ -O2 -shared -fPIC "$T/kernel_trace.cpp" -I"$LIB/include" -I"$CUDA_HOME/include" \
    -L"$LIB/lib" -l:libcupti.so.13 -o "$out/trace.so"
python "$T/activity_trace.py" "$BF" "$out/mux" --library "$out/trace.so" --binary "$CLI"
python "$T/activity_trace.py" "$BF" "$out/vllm" --library "$out/trace.so"
python "$T/activity_trace.py" "$BF" "$out/plain/vllm"
python "$T/activity_trace.py" "$BF" "$out/plain/muxrt" --binary "$CLI"
for engine in muxrt vllm; do
    cp "$out/plain/$engine/client.json" "$out/plain/$engine.json"
done
python "$T/check_activity_trace.py" "$out" "$BF" --compact
python "$T/check_activity_trace.py" replays/evidence/agent-mix/bf16-matrix/activity "$BF"
```
