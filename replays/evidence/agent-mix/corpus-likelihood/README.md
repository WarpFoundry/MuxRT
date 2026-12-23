# Qwen3-4B conditional perplexity on technical documents

This is a diagnostic on local documentation, including English, Chinese,
code and tables. It does not measure free generation or throughput.
The [sampler](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/corpus_likelihood.py)
uses six documents pinned to 9fdd6b83. Within each document it takes
one disjoint passage from the beginning of each quarter, with 64, 256,
512 or 768 prefix tokens followed by 128 target tokens. It disables
tokenizer truncation before slicing and checks the same token schedule
digest for both checkpoints. The probe scores 3072 positions, excluding
the initial prefixes. Each of the 24 passages starts with a new context.

For each token the probe records the model's distribution before feeding
back the actual document token. MuxRT reads logits from a private build
of the dense worker and normalizes in FP64 on the host. vLLM 0.35.0
uses trace replay with log probabilities. Both run one request at a time
on the RTX 5060 Ti with two available sessions, 1024-token contexts,
16-token pages, BF16 KV and no prefix reuse or speculation. BF16 uses
full reduction. NVFP4 uses the same external compressed-tensors artifact
in both engines. Native layouts are projection-cache-36 and fp4-all.

Perplexity is the exponential of mean negative log probability across
all target tokens, lower is better. A maximum-probability hit counts a
reference token tied for first as correct. The native probe records the
greedy ID before forcing the target. The vLLM replay reports the maximum
entry in a map that includes the forced target. On ties that entry can
depend on map order, so its ID is unsuitable for free-generation claims.

| Precision | Engine | NLL per token | Perplexity | Max probability hits | Recorded ID equals target |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | MuxRT | 3.869773 | 47.931518 | 1096 | 1074 |
| BF16 | vLLM | 3.869214 | 47.904732 | 1094 | 1094 |
| NVFP4 | MuxRT | 3.921837 | 50.493092 | 1072 | 1053 |
| NVFP4 | vLLM | 3.921836 | 50.493081 | 1072 | 1072 |

Switching to NVFP4 increased perplexity by 5.344% on MuxRT and
5.403% on vLLM. Both had higher loss on 22/24 passages. The engines
had identical NVFP4 maximum-probability hit sets. Their mean absolute
target NLL difference was 0.000000585, with a maximum of 0.000343.
BF16 had seven exclusive hits on MuxRT and five on vLLM. Mean absolute
NLL difference was 0.02598 and the maximum was 0.54719.

The two precision changes track one another on these documents. These
data cannot isolate weight quantization from activation arithmetic or
explain the three earlier asynchronous lookup losses. The single-stream
forced continuations do not supersede the [free-generation audit](../four/refresh/shared-client/README.md).

## Memory pressure control

Holding 12800 MiB free before import and launch selected gate-cache-36
instead of projection-cache-36. The same instrumented worker produced
identical recorded IDs, target losses, maximum-token losses and CUDA
graph flags across all 3072 positions. This control covers only these
single-request prefixes. It does not establish full-logit equality or
equivalence under concurrent batching.

## Reproduction

From a Git checkout containing the pinned revision, set CLI to the
installed executable and BF and FP to the respective checkpoints.
Use the CUDA 13 dense worker build environment and the vLLM 0.35.0
Python environment. The gate control uses the 16 GiB idle card fixture.
The checker pins the archived worker binary, descriptor, GPU, runtime,
schedule and model file hashes. Rebuilding on a different toolchain
can change the worker hash. Audit the checked-in evidence with the last
command using this directory as OUT.

```bash
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T:$PWD/tests/plugins"
OUT=$(mktemp -d)
python "$T/decode_likelihood.py" "$CLI" "$OUT/probe" --build
cp "$(dirname "$CLI")/muxrt-cuda-probe" "$OUT/probe/bin/"
BIN="$OUT/probe/bin/muxrt"
for mode in bf16 nvfp4; do
    model="$BF"
    policy=full
    if [[ "$mode" == nvfp4 ]]; then model="$FP"; policy=observe; fi
    python "$T/decode_likelihood.py" "$model" "$OUT/$mode-native.json" --corpus --native "$BIN"
    VLLM_CACHE_ROOT="$OUT/cache-$mode" python "$T/decode_likelihood.py" "$model" "$OUT/$mode-stock.json" --corpus --vllm "$policy"
done
python "$T/decode_likelihood.py" "$BF" "$OUT/bf16-gate.json" --corpus --native "$BIN" --free-mib 12800
python "$T/check_corpus_likelihood.py" "$OUT" "$BF" "$FP" --gate
```
