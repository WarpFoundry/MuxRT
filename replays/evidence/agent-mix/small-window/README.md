# Qwen3-0.6B BF16 on RTX 5060 Ti

The 4b2c0f16 CUDA worker and vLLM 0.35.0 used identical checkpoint
files, a 1024-token limit, two sessions, 128 blocks of 16 tokens
(224 MiB BF16 KV), full BF16 matmul reductions and greedy generation.
Neither used speculative decoding, pruning or prefix reuse. The CUDA
worker used the optional SM120 row cache and a 2507 MiB resident grant.
The older worker used FP32 KV and 2069 MiB. Its results are historical
quality checks only.

## Single request

Each fresh process warmed up once before 16 prompts of 1 to 960 tokens,
repeated in reverse. Each generated 64 tokens ignoring EOS. Prompt rate
divides total input tokens by summed time to first token. Decode rate
divides 2016 tokens by summed elapsed time between first and last tokens.
MuxRT uses dispatch completion times, vLLM uses async generator delivery
times. End-to-end throughput uses caller wall time across all requests.

| Run | Engine | Prompt tokens/s | Decode tokens/s | End-to-end tokens/s |
|---|---|---:|---:|---:|
| 1 | vLLM | 23605.74 | 277.76 | 261.95 |
| 1 | MuxRT | 28947.07 | 309.56 | 292.14 |
| 2 | vLLM | 23908.20 | 277.50 | 261.94 |
| 2 | MuxRT | 25653.67 | 304.65 | 285.13 |

The first vLLM process ran before tuning the row layout. The second
pair ran after tuning. Two local repetitions cannot establish a general
speedup. Both engines repeated their own outputs exactly. Across engines,
22 of 32 streams agreed in full, including repeated prompts.

## Scored generations

The separate original and holdout panels used 32 pairs each with
110 ms arrival offsets. Each response was scored up to the first chat
stop. The MuxRT requests used default scheduling with no step slicing.

| Engine | Original / 64 | Holdout / 64 |
|---|---:|---:|
| vLLM | 19 | 20 |
| Previous MuxRT | 19 | 22 |
| Current MuxRT | 19 | 21 |

All vLLM successes were retained. The new worker gained lookup/22
over vLLM and lost lookup/8 against the previous worker. Absolute
lookup accuracy remains low. The two 4B mixed replays in this directory
also match all previous BF16 and NVFP4 outputs in the same precision.

## Reproduction

Use the math-preview CLI, CUDA 13.0, the BF16 and NVFP4 4B models
and the stock 0.6B BF16 model. OLD points to the math-preview CLI
with the previous 57d90f7e worker. Run one GPU process at a time.
The checker reads compressed archives pinned to the measured builds.
Its nonzero exit reports the outstanding historical answer loss.

```bash
d=$(mktemp -d)
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
export VLLM_CACHE_ROOT="$d/cache"
mkdir -p "$d/bin"
cp "$BIN" "$d/bin/muxrt"
sh extensions/dense-cuda/build.sh "$d/plugins"
for suffix in '' 2; do
    "$VLLM_PY" "$T/staggered_vllm.py" "$S" "$d/vllm$suffix.json" --serial --full-reduction
    python3 "$T/prefill_slice.py" "$S" "$d/bin/muxrt" "$d/final$suffix.json" --serial --slice-ms 0
done
python3 "$T/prefill_slice.py" "$S" "$OLD" "$d/previous.json" --serial --slice-ms 0
for panel in quality holdout; do
    "$VLLM_PY" "$T/staggered_vllm.py" "$S" "$d/vllm-$panel.json" --full-reduction "--$panel"
    for arm in final previous; do
        cli="$d/bin/muxrt"
        if [ "$arm" = previous ]; then cli="$OLD"; fi
        python3 "$T/prefill_slice.py" "$S" "$cli" "$d/$arm-$panel.json" --staggered --slice-ms 0 "--$panel"
    done
done
python3 "$T/prefill_slice.py" "$BF" "$d/bin/muxrt" "$d/bf16.json" --mixed --peers --slice-ms 0
python3 "$T/prefill_slice.py" "$FP" "$d/bin/muxrt" "$d/nvfp4.json" --mixed --peers --slice-ms 0
for test in bf16_prefill bf16_rows; do
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_120f -Isrc/plugins/devices/cuda/native/include "tests/fixtures/native_pages/$test.cu" -o "$d/$test"
    "$d/$test"
done
python3 extensions/dense-cuda/tests/reduction_policy.py "$d/plugins/qk-norm" "$BF" "$FP" "$S"
bash extensions/dense-cuda/tests/check.sh "$d" "$S" qk-norm
python3 "$T/check_small_window.py" "$S" "$BF" "$FP"
```
