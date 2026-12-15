# Incremental decode on identical answer histories

Each of the [128 prompts](../README.md) starts once. After scoring
the next token, both engines append the canonical target to the
request and continue with the existing KV cache. The 16 repeated
lookup prompts remain in the panel. The first 128 predictions use
prefill. The remaining 1,531 use one-token decode. We exclude stops
and measure no speed in these instrumented runs.

The private MuxRT worker records the GPU greedy choice and vocabulary
scores after the CUDA graph or prefill completes and before overriding
the returned token. The checker verifies the graph path for every
step. Host scoring uses FP64 log-softmax. In the installed vLLM 0.35.0
environment, v1/worker/gpu/sample/sampler.py applies trace replay to
the selected token before computing its log probability together
with the top token from the unmodified logits. Both wrappers verify
the returned trace against the complete target sequence. Each run
uses the same checkpoint and reduction policy as its parent control.

## RTX 5060 Ti, original cache and default budget

| Precision | First targets correct | Decode targets correct | Decode perplexity | Whole answer perplexity | Different top tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 109/128 | 1521/1531 | 1.061188 | 1.202533 | 0 |
| NVFP4 | 69/128 | 1523/1531 | 1.030793 | 1.634728 | 0 |

The largest absolute log probability difference between engines
over incremental steps was below 3.61e-7 in BF16 and 1.86e-7 in
NVFP4. The checker requires matching top tokens and at most 1e-5
absolute difference for target and top log probabilities.

Against [recomputing each prefix](../README.md), 14 BF16 and four
NVFP4 positions exceed that log probability tolerance in each engine.
No winner changes. In mixed free generation the same history lasts
only through the first off-target choice or the end of the answer.
Within this range 1,416 BF16 and 1,408 NVFP4 choices matched their
respective mixed runs. Later free-running steps have different inputs
and are excluded from this specific comparison. The [six-control
retention gate](../../packed/README.md) remains open.

## Reproduction

Use the parent environment and set CLI to the original binary. Use the
full-reduction compilation cache for BF16 and the original default
cache for NVFP4. The last two commands check archived gzip receipts.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
d=$(mktemp -d)
"$PY" "$T/decode_likelihood.py" "$CLI" "$d/build" --build
mkdir "$d/full"
cp -a "$d/build/bin" "$d/build/plugins" "$d/full/"
sed -i '2i\  "bf16_reduction": "full",' "$d/full/plugins/qk-norm/plugin.json"
"$PY" "$T/decode_likelihood.py" "$BF" "$d/bf16-native.json" --native "$d/full/bin/muxrt"
VLLM_CACHE_ROOT="$BF_CACHE" "$OM" "$T/decode_likelihood.py" "$BF" "$d/bf16-stock.json" --vllm full
"$PY" "$T/decode_likelihood.py" "$FP" "$d/nvfp4-native.json" --native "$d/build/bin/muxrt"
"$OM" "$T/decode_likelihood.py" "$FP" "$d/nvfp4-stock.json" --vllm observe
"$PY" "$T/check_decode_likelihood.py" bf16 "$BF"
"$PY" "$T/check_decode_likelihood.py" nvfp4 "$FP"
```
