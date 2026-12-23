# Four-way streaming with historical answer retention

MuxRT host c21534c5, dense worker 29d416bf, vLLM 0.35.0 and one
RTX 5060 Ti. Each precision uses identical checkpoint and tokenizer
files, greedy decoding, four 1024-token slots, BF16 KV, 16-token pages,
no pruning, no prefix reuse and no speculation. BF16 uses full reductions
and projection-cache-36. NVFP4 uses the same compressed-tensors release
on both engines, standard reductions and fp4-all on MuxRT. The two
precisions have separate scores.

Use the [shared client boundaries](../../client/stream/README.md).
One warm-up burst precedes 16 four-request bursts with 64 generated
tokens per request. Prefill ends on receipt of the last first token.
Decode excludes earlier tokens. First-token latency is per request.
Both phases include service and local transport overhead.

The [audit](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_stream_retention.py)
validates both orders and requires each native run to retain the union
of current vLLM successes, both orders of the original and refreshed
asynchronous vLLM runs, the original streaming vLLM pair, and the
previous native control. Only the new streaming results supply timing
comparisons. This development panel reuses 64 questions. Reversing
engine order does not add independent questions.

## BF16

| First service | MuxRT prefill / decode tok/s | vLLM prefill / decode tok/s | Gains | Mean first token ms, MuxRT / vLLM |
| --- | ---: | ---: | ---: | ---: |
| MuxRT | 6082.77 / 230.87 | 5669.05 / 186.41 | 7.30% / 23.85% | 174.49 / 202.48 |
| vLLM | 6073.10 / 231.23 | 5707.42 / 186.66 | 6.41% / 23.87% | 174.75 / 218.81 |

MuxRT solved 56/64 in each order and retained all reference successes.
vLLM solved 54/64. Only lookup/3 and sort/2 differed before the first
stop token, both correct on MuxRT. Counting all 64 forced tokens gave
25 and 24 different streams respectively. All native tokens matched
the earlier native control.

## NVFP4

| First service | MuxRT prefill / decode tok/s | vLLM prefill / decode tok/s | Gains | Mean first token ms, MuxRT / vLLM |
| --- | ---: | ---: | ---: | ---: |
| MuxRT | 24744.19 / 484.03 | 21114.37 / 464.19 | 17.19% / 4.27% | 42.99 / 57.55 |
| vLLM | 24781.75 / 483.41 | 21144.77 / 464.17 | 17.20% / 4.14% | 42.98 / 58.34 |

Both engines solved the same 31/64 items in both orders. All first
tokens matched across engines. Eight streams differed before the stop
and 31 differed including forced continuations in each order. Native
outputs matched the previous native control. Both current engines missed
lookup/25, lookup/29 and lookup/31 from the original asynchronous vLLM
results. The combined quality gate fails. The gap between this checkpoint
and BF16 remains substantial even within the reference engine.

## Reproduce

Use a fresh OUT directory, installed CLI, local BF and FP checkpoints,
and the vLLM environment. To audit existing data, run just the final
Python command for each precision with OUT set to this directory.
The NVFP4 check exits nonzero for the historical losses above.

```bash
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
for mode in bf16 nvfp4; do
    model=$BF
    if [[ $mode == nvfp4 ]]; then model=$FP; fi
    export VLLM_CACHE_ROOT="$OUT/cache-$mode"
    for tag in "$mode-muxrt" "$mode-vllm" "$mode-reverse-vllm" "$mode-reverse-muxrt"; do
        opts=()
        if [[ $tag == *muxrt ]]; then opts=(--binary "$CLI"); fi
        python "$T/client_burst.py" "$model" "$OUT/$tag.json" --stream "${opts[@]}"
    done
    python "$T/check_stream_retention.py" "$OUT" "$model" "$mode"
done
```
