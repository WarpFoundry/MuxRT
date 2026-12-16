# Qwen3-0.6B BF16 normalization on RTX 5060 Ti

The dense model plugin owns normalization, the residual buffer and its
rounding. The host, device budget, session state format and greedy
tie-breaking rule remain unchanged. This change applies to the
1024-channel full-window path. It uses the existing four warps per
row, reduces even and odd channel squares across the four stripes
before the warp sum, and applies the learned weight in FP32. The
two residual additions in each layer stay in FP32, with a BF16 carry
entering the following attention addition. We retain the existing
BF16 projections, KV, logits and original unpruned checkpoint.

## Numerical diagnosis

On lookup/7 of seed 408024, the old single-request projection scores
for IDs 17 and 24 were about 27.21947 and 27.29247. Both became 27.25
in BF16. The lower ID won. The new model and the stock control emit
24 as their first ID. The correct answer is 908.

Inspection of vLLM 0.35.0's compiled Torch 2.14.0 CUDA graph showed
that the compiler combined RMS normalization with weighting and
residual additions. The native IR alone suggested earlier rounding.
The [probe](trace.json) captures actual matrix arguments and attention
boundaries for the 895-token prompt. Input normalization differed
at 247730 of 916480 BF16 elements in the previous implementation.
Moving the rounding boundaries alone left up to four differences per
normalization in the first three layers. The revised reduction matched
all seven observed outputs on each layer with the recorded projection
inputs. Each projection is supplied by the control. The probe does
not establish identical end-to-end logits. Capture runs are untimed.

## Four active requests

All panels use the [shared client](../../four/refresh/shared-client/README.md)
with 448 MiB of KV, four 1024-token slots, full BF16 reductions, no
prefix reuse, no speculation and 64 greedy outputs per prompt. Each
panel has 32 short exact answers and 32 inventory lookups. The checker
rejects duplicate input IDs across panels. The first four sets were
used during development and comparisons were collected at different
times. Seed 7831037 was run after building worker
`dbd8f5379a788825aa11f2c9800db3d1da3f3bf1b14e88dd339b386e94f28cab`
in both engine orders. Count that set once for quality.

| Seed | Previous MuxRT | MuxRT | vLLM | Prefill change vs vLLM | Decode change vs vLLM |
|---|---:|---:|---:|---:|---:|
| 408024 | 23 | 24 | 24 | +10.81% | +4.87% |
| 20261216 | 26 | 25 | 25 | +17.76% | +5.39% |
| 190731 | 21 | 20 | 20 | +11.85% | +6.32% |
| 812249 | 25 | 25 | 25 | +17.73% | +6.00% |
| 7831037 native first | 26 | 26 | 26 | +12.63% | +6.16% |
| 7831037 vLLM first | 26 | 26 | 26 | +13.11% | +7.08% |

The current engines agree on every first ID and success set. Later
tokens can diverge. Relative to 02943521 the worker gained lookup/7
but lost lookup/29 on 20261216 and lookup/22 on 190731. Overall the
old worker solved one more problem. The change targets the specified
vLLM baseline. These small synthetic panels cannot establish general
accuracy or improvements over every previous build.

The [document matrix](../README.md) still had 24 stable continuations
across repeated inputs. At one active request with 64 input tokens,
prefill fell 1.9% against 02943521. The four-request opening sweep
matched all generated IDs with and without expansion in both orders.

## Reproduction

Use the [parent environment](../README.md), Q06, CLI and a second
installation PREVIOUS built at 02943521. OUT is an empty absolute
directory. Raw layer buffers stay local. Run the following at the
repository root.

```bash
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix/residual
export PYTHONPATH="$PWD/$T"
mkdir "$OUT/stock"
python "$T/bf16_boundary.py" "$Q06" "$OUT/stock"
nvcc --shared -Xcompiler=-fPIC -std=c++17 -arch=sm_120 -O3 -DMUXRT_DENSE_CUBLAS \
  --default-stream per-thread -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
  -Isrc/plugins/devices/cuda/native/include -Iextensions/dense-cuda -I"$MUXRT_CUBLAS_ROOT/include" \
  "$T/bf16_boundary.cu" -o "$OUT/replay.so"
python "$T/check_bf16_boundary.py" "$Q06" "$OUT/stock" "$OUT/replay.so"
for seed in 408024 20261216 190731 812249 7831037; do
    python "$T/client_burst.py" "$Q06" "$OUT/native-$seed.json" --seed "$seed" --stream --binary "$PREVIOUS"
    if [[ $seed == 7831037 ]]; then continue; fi
    python "$T/client_burst.py" "$Q06" "$OUT/stock-$seed.json" --seed "$seed" --stream
    python "$T/client_burst.py" "$Q06" "$OUT/exact-$seed.json" --seed "$seed" --stream --binary "$CLI"
done
mkdir "$OUT/hold"
for tag in bf16-muxrt bf16-vllm bf16-reverse-vllm bf16-reverse-muxrt; do
    opts=()
    if [[ $tag == *muxrt ]]; then opts=(--binary "$CLI"); fi
    python "$T/client_burst.py" "$Q06" "$OUT/hold/$tag.json" --seed 7831037 --stream "${opts[@]}"
done
python "$T/check_bf16_residual.py" "$E" "$Q06"
python "$T/check_client_burst.py" "$E/hold" "$Q06" bf16 --stream --seed 7831037
python "$T/bf16_matrix.py" "$Q06" "$OUT/Qwen3-0.6B-muxrt.json" --binary "$CLI"
python "$T/shared_opening.py" "$OUT/openings.json" --model "$Q06" --binary "$CLI"
```
