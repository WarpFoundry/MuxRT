# Single active request on the shared streaming client

Run the [same checkpoint and runtime settings](../README.md) with one
active request at a time. Each service still has four available slots,
a 1024-token context and 576 MiB BF16 KV. Splitting each four-request
group into singletons changes neither request order nor token IDs.
We warm the first prompt once and measure all 64 prompts. The two orders
repeat the same workload. The [client protocol](../../client/stream/README.md)
starts the timer immediately before sending a JSON line. Prefill counts
prompt tokens through the first received token. Decode counts 63 tokens
between the first and final deliveries. Both intervals include service
and transport overhead. Delivered throughput counts all 64 output tokens.
No internal engine clock enters these rates.

## BF16

| First engine | Engine | Prefill tok/s | Decode tok/s | Delivered tok/s | Mean / P95 first token ms |
| --- | --- | ---: | ---: | ---: | ---: |
| MuxRT | MuxRT | 5331.36 | 57.05 | 54.59 | 67.99 / 142.73 |
| MuxRT | vLLM | 4923.16 | 48.38 | 46.52 | 73.63 / 151.60 |
| vLLM | MuxRT | 5343.74 | 57.02 | 54.58 | 67.84 / 142.33 |
| vLLM | vLLM | 4909.33 | 48.39 | 46.52 | 73.84 / 151.46 |

All four runs matched all 4096 token IDs including continued generation
after the answer terminator. Both engines scored 56/64. Prefill gains
were 8.29% and 8.85%. Decode gains were 17.91% and 17.84%. Each row
below groups eight distinct prompts of equal length. Columns give
percentage throughput changes relative to vLLM in each service order.

| Length | Prefill native first | Prefill stock first | Decode native first | Decode stock first | Correct |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 33 | 16.65 | 17.23 | 17.71 | 17.65 | 8 |
| 38 | 16.84 | 17.23 | 17.57 | 17.59 | 5 |
| 52 | 16.39 | 19.14 | 17.58 | 17.61 | 8 |
| 61 | 15.44 | 15.96 | 17.92 | 17.63 | 7 |
| 463 | 5.97 | 6.53 | 17.84 | 17.73 | 8 |
| 607 | 7.18 | 7.91 | 18.19 | 18.14 | 8 |
| 751 | 7.09 | 7.28 | 18.29 | 18.29 | 5 |
| 895 | 6.11 | 6.51 | 18.19 | 18.07 | 7 |

## NVFP4

| First engine | Engine | Prefill tok/s | Decode tok/s | Delivered tok/s | Mean / P95 first token ms |
| --- | --- | ---: | ---: | ---: | ---: |
| MuxRT | MuxRT | 20076.17 | 129.42 | 126.78 | 18.06 / 34.14 |
| MuxRT | vLLM | 13548.83 | 124.04 | 119.70 | 26.76 / 41.46 |
| vLLM | MuxRT | 20096.61 | 129.32 | 126.68 | 18.04 / 34.13 |
| vLLM | vLLM | 14062.47 | 123.98 | 119.87 | 25.78 / 40.50 |

All four runs matched all 4096 NVFP4 token IDs. Both engines scored
31/64, including zero of the eight 38-token tasks. Compared with BF16,
both engines lost substantial accuracy on this panel. The original
asynchronous vLLM successes lookup/25, lookup/29 and lookup/31 are
missing from both serial engines. The parent retention check remains
open. A serial pass cannot supersede a concurrent failure.

Prefill gains were 48.18% and 42.91%. The largest differences occurred
on short inputs. For example, at 33 tokens the first order averaged
9.13 ms in MuxRT and 19.09 ms in vLLM. This service comparison cannot
attribute those differences to specific kernels. Decode gains were
4.34% and 4.31%.

| Length | Prefill native first | Prefill stock first | Decode native first | Decode stock first | Correct |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 33 | 109.09 | 95.19 | 3.72 | 3.64 | 8 |
| 38 | 114.72 | 99.45 | 3.66 | 3.80 | 0 |
| 52 | 102.68 | 99.75 | 3.40 | 3.64 | 8 |
| 61 | 106.64 | 96.76 | 3.79 | 3.64 | 4 |
| 463 | 33.91 | 29.70 | 4.12 | 3.73 | 2 |
| 607 | 36.23 | 33.42 | 5.47 | 5.60 | 5 |
| 751 | 23.48 | 18.41 | 5.46 | 5.18 | 1 |
| 895 | 20.64 | 18.41 | 5.06 | 5.16 | 3 |

## Reproduction

Use the unchanged default plugin with the CLI and vLLM environment
from the parent replay. Set MODEL and mode to the checkpoint directory
and its precision (bf16 or nvfp4). Use a separate VLLM_CACHE_ROOT per
precision. The per-length audit expects the parent four-way records
to check that the builds, runtime and hardware match.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
out=$(mktemp -d)
for tag in muxrt vllm reverse-vllm reverse-muxrt; do
    opts=()
    if [[ $tag == *muxrt ]]; then opts=(--binary "$CLI"); fi
    python "$T/client_burst.py" "$MODEL" "$out/$mode-$tag.json" --stream --width 1 "${opts[@]}"
done
python "$T/check_client_burst.py" "$out" "$MODEL" "$mode" --stream --width 1
python "$T/check_solo_lengths.py" replays/evidence/agent-mix/four/refresh/solo "$MODEL" "$mode"
```
