# BF16 view placement by measured savings

Worker e2e62e37 on RTX 5060 Ti 16 GB, CUDA 13 with the optional CUTLASS
and FlashInfer headers. This experiment changes the contents of an
optional cache within the same fixed allocation. It keeps original BF16
weights, full reductions, four sessions and packed decode projections.

## Isolated worker

Run [bf16_views.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/bf16_views.py)
with the installed plugin, original checkpoint and result path. The
fixture creates a temporary descriptor, pins single-copy storage and
requests the same grant for both policies. Fixed placement keeps the
attention projections for a prefix of layers. Measured placement probes
the specified number of input rows during load and chooses whole matrices
by estimated time saved. Actual probe savings and copy counts are in the
records. The lengths are supplied explicitly to both the probe and the
requests. A different request mix can change the outcome.

For each length launch four fresh workers in fixed, measured, measured,
fixed order. Load is mean wall time for the load command after pool
preparation. Warm latency is the median over 24 open-and-tick requests
per policy after four warmups per worker. Each prompt requests one token.
All 16 tokens for each length matched across workers. These synthetic
inputs do not establish task accuracy.

| Model | Rows | Fixed vs measured load ms | Fixed vs measured warm ms | Warm reduction |
|---|---:|---:|---:|---:|
| SmolLM2-1.7B-Instruct | 96 | 1327 / 1437 | 16.455 / 15.464 | 6.02% |
| SmolLM2-1.7B-Instruct | 263 | 1326 / 1476 | 27.231 / 26.878 | 1.30% |
| SmolLM2-1.7B-Instruct | 384 | 1325 / 1489 | 35.154 / 34.817 | 0.96% |
| Qwen3-0.6B | 96 | 673 / 778 | 5.599 / 5.675 | −1.36% |
| Qwen3-0.6B | 263 | 672 / 778 | 8.989 / 9.058 | −0.78% |
| Qwen3-0.6B | 384 | 678 / 785 | 11.200 / 11.038 | 1.44% |

The worker peak grants were 4577 MiB for SmolLM2 and 2153 MiB for
Qwen3, including 608 and 228 MiB for optional views respectively.
These numbers are allocator limits. On SmolLM2 both 96-row runs chose
19 down projections. At 384 rows both chose nine gate/up products but
disagreed about the remaining 32 MiB. Qwen3 slowed at two lengths.
Keep this probe opt-in. Even on the best case, roughly 111 requests
would be needed to recover the added load time at the observed median.

```sh
T=replays/benchmarks/native_stock
python "$T/bf16_views.py" "$APP/plugins/plain" "$HOME/models/SmolLM2-1.7B-Instruct" smol.json --depth 19
python "$T/bf16_views.py" "$APP/plugins/qk-norm" "$HOME/models/Qwen3-0.6B" qwen.json --depth 19
```

## Four-way client comparison

Repeat the [SmolLM2 service replay](../streaming/README.md#two-launch-orders-with-optional-views)
with the same BF16 weights and KV, full reductions, no pruning, prefix
reuse or speculation, same seed, greedy sampling and 4600 MiB budget.
Use the plain descriptor with `bf16_prefill_cache` enabled and
`bf16_prefill_probe_tokens` set to 263, the known combined prompt length.
Do not pin the storage profile. Both orders selected
`prefill-measured-263-19`. The native release used CPU placement
`pair` and vLLM 0.35.0 inherited the full CPU set. The comparison
excludes startup. Both engines completed the same one-output and
64-token streamed bursts. Input includes delivery of all first tokens.
Decode counts delivered tokens after the last row started.

| Launch order | Input tok/s, native vs vLLM | Gain % [paired 95% interval] | Decode tok/s, native vs vLLM | Gain % [paired 95% interval] |
|---|---:|---:|---:|---:|
| vLLM first | 9497.48 / 8738.73 | 8.68 [4.28, 13.85] | 530.05 / 437.06 | 21.28 [20.46, 21.93] |
| Native first | 9374.47 / 7962.93 | 17.73 [10.02, 25.44] | 528.04 / 435.81 | 21.16 [20.79, 21.55] |

The first order misses the 10% input target. The higher relative gain
in the reverse run mostly reflects a slower vLLM result. Native mean
time to first token was 27.98 and 27.85 ms compared with 27.99 and
27.08 ms. Process-group peaks sampled at 20 ms were 4398 MiB for MuxRT
and 4552 MiB for vLLM. Both retained the same 21 of 32 correct answers.
One token on add/1 differed before EOS. All 32 isolated and 2048 streamed
native tokens per order matched the prior fixed-view replay. This does
not establish accuracy across other inputs. The check should exit 1.

```sh
T=replays/benchmarks/native_stock
R=replays/evidence/agent-mix/bf16-matrix/alternate/measured-views/service
python "$T/check_client_burst.py" "$R" "$HOME/models/SmolLM2-1.7B-Instruct" bf16 \
  --engine-target --isolate-first --budget-mib 4600 --seed 93624173 \
  --sequence-profile extensions/dense-cuda/plain/plugin.json
```
