# Automatic resident layouts on RTX 5060 Ti

Local Linux rc38 archive SHA-256
`73ca3c4f7663e4b44858b659be2cb1366ffcc8da729ce9e21b12cfe2b80f322b`.
The host resolved each deployment before starting the worker. The test
executed that exact catalog with normal fixed-pool checks enabled.
No manual cache layer counts were used.

| Local deployment | BF16 cached layers | BF16 resident MiB | NVFP4 resident MiB |
|---|---:|---:|---:|
| BF16 only | 36 | 11,293 | — |
| NVFP4 only | — | — | 4,462 |
| Both | 18 | 9,997 | 4,462 |

Each instance also budgets 16 MiB of work. The entries in co-resident.json
give the selected ID, resident MiB and work MiB. With both models loaded,
the test alternates four pairs of requests, two pairs per model. Each
produces 16 tokens per request and stays at width two for all 15 decode
steps. All 128 generated tokens matched the corresponding isolated runs.
This checks co-residency and output stability. It does not measure
simultaneous mixed throughput or tail latency.

A separate local pressure check held a temporary CUDA allocation while
resolving BF16 alone. With 10,699 MiB free it selected 18 layers. With
9,499 MiB free it omitted the cache. After release, 15,473 MiB free
allowed 36 layers again. These readings depend on system usage.
Re-resolution never changes a live worker's grant.

## BF16 paired chat

Three warm passes of eight pairs, 64 forced tokens per request, used
the automatic 36-layer layout. The archived [vLLM control](../bf16-pair-cache/README.md)
uses the same files and BF16 precision on the same GPU, greedy decoding,
no pruning or speculation, prefix reuse off and a 288 MiB BF16 KV pool.

| Median tokens/s | MuxRT | vLLM 0.35.0 | Gain |
|---|---:|---:|---:|
| Prefill | 5522.90 | 5435.62 | 1.61% |
| Decode | 105.81 | 96.41 | 9.75% |
| End to end | 102.90 | 94.13 | 9.32% |

Every tested continuation matched. The paired [quality controls](../recipe-pairs/README.md)
and rc38 both scored 137/384 on MMLU-Pro plain and 28/32 on short
answers, with identical choices and generated sequences. Native timing
archives omit lifecycle metadata with device UUIDs.

## Reproduction

Use the released binary with the public checkpoint directories and
frozen plain panel. The integration test expects the capacity shown above.

```sh
python3 -m tests.plugins.native_auto_layout "$MUXRT" "$BF" "$FP"
python replays/benchmarks/native_stock/check_auto_residency.py "$BF" plain.json
```

See the [layout contract](../../../../docs/model-packages.md#optional-native-resident-layouts)
for the selection rule and startup constraints.
