# Qwen3-4B generation when another request arrives

The [math-preview release](../README.md) matched the archived vLLM
0.35.0 solo control for every generated token on the [serial length
fixture](../../../../README.md) in each precision. This test checks
whether MuxRT reproduces those same solo outputs with another request
present. It makes no claim about concurrent vLLM outputs.

On the RTX 5060 Ti we pair the shortest prompt with the longest and
continue inward. Every prompt runs once as the first request and once
as the second, 250 ms apart. Both emit 64 greedy tokens with no stops.
All runs use identical weights within a precision, 288 MiB BF16 KV,
no pruning, prefix reuse or speculation. The checker verifies the
recorded shared dispatch timestamps and cache lengths for each pair.
The fixture has no answer labels. A token change measures reproducibility,
not an accuracy loss.

Default scheduling lets requests share decode after separate prefills.
Mixed scheduling caps prefill at 256 tokens in BF16 and 320 in NVFP4.
A long second prompt can share its chunks with ongoing decode. A short
second prompt still runs prefill separately. These are wall-clock arrivals,
so the exact token at which a peer joins can differ across workers.

## Private BF16 workers

* Split uses eight attention partitions for both widths.
* Rows adds independent single-row QKV, attention output, gate/up and
  down projection launches during paired decode.
* Shared retains the fixed split and one-row down projections. QKV,
  attention output and gate/up read each original weight once for two
  independent FP32 accumulators with the single-request shuffle order.

The standalone CUDA test compares the shared kernel with each existing
single-request projection on eight seeded pairs. QKV matched 98,304
BF16 elements, attention output 40,960 and cached gate/up 311,296.
A separate comparison against one-row cuBLAS down differed on 8 of
40,960 elements. Down therefore keeps its original cuBLAS calls.

## Results

The interval is the median time between consecutive width-two decode
completions on the second stream. It excludes prefill and single-row
steps. Each arm ran once after warmup. Counts refer to 32 sequences,
2,048 tokens per arm. Differences after an EOS still count here.

| Precision | Scheduling | Worker | Different sequences | Median paired interval, ms |
|---|---|---|---:|---:|
| BF16 | Default | Release | 11 | 19.066 |
| BF16 | Default | Rows | 0 | 34.724 |
| BF16 | Default | Shared | 0 | 25.090 |
| BF16 | Mixed | Release | 9 | 19.071 |
| BF16 | Mixed | Split | 10 | 19.038 |
| BF16 | Mixed | Rows | 1 | 34.724 |
| BF16 | Mixed | Shared | 1 | 25.063 |
| NVFP4 | Default | Release | 0 | 8.119 |
| NVFP4 | Mixed | Release | 1 | 8.111 |

In both Rows and Shared the remaining BF16 difference is the ongoing
32-token prompt at generated index 14 (zero-based), the first of three
steps sharing a 513-token prefill. In NVFP4, the 255-token prompt shared
steps 31 and 32 with a 511-token prefill and diverged at index 50.
These observations locate the first changed outputs. A later difference
can reflect earlier changes in KV. No private worker is promoted.

## Replay

Use the same setup as the parent. BIN points to the extracted
math-preview CLI, BF and FP to the corresponding checkpoints. Keep
the GPU idle between tests. The last command checks the archived runs
and exits nonzero if any route differs from solo.

```sh
T=replays/benchmarks/native_stock
d=$(mktemp -d)
mkdir "$d/default"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_120f --default-stream per-thread \
    -Isrc/plugins/devices/cuda/native/include -I"$MUXRT_CUBLAS_ROOT/include" \
    "$T/peer_vector.cu" -ldl -o "$d/test"
"$d/test"
for route in split rows shared; do
    python3 "$T/peer_decode.py" "$BIN" "$d/$route" "$route"
done
for arm in bf16 nvfp4 bf16-split bf16-rows bf16-shared; do
    model="$BF"
    cli="$BIN"
    case "$arm" in
        nvfp4) model="$FP" ;;
        bf16-*) cli="$d/${arm#bf16-}/bin/muxrt" ;;
    esac
    python3 "$T/prefill_slice.py" "$model" "$cli" "$d/$arm.json" --peers --mixed --slice-ms 0
    if [ "$arm" != bf16-split ]; then
        python3 "$T/prefill_slice.py" "$model" "$cli" "$d/default/$arm.json" --peers --slice-ms 0
    fi
done
python3 "$T/check_peer_decode.py" "$BF" "$FP"
```
