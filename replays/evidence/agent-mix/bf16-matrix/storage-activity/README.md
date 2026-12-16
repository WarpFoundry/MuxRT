# BF16 storage costs on four active sessions

SmolLM2-1.7B-Instruct ran on RTX 5060 Ti with the [same isolated requests](../isolated/README.md)
and worker from f3845e58. Use the unmodified checkpoint with BF16 KV, full
reductions, four 1024-token slots, greedy decoding and no prefix reuse,
pruning or speculation. The sequence profile and seed stayed fixed.

## Controls without CUPTI

Both MuxRT configurations had a 4600 MiB planning limit. The default
resident plan requires 4642 MiB including work space. Setting
`bf16_compact_vocab=true` in a separate installation of the plain
plugin reduces that requirement to 4596 MiB, allowing unpacked
projections without an extra row cache. Both installations use the
same worker binary. The limit is unchanged across the four runs.
Reported peaks use 20 ms sampling and can miss transient allocations.

| Run | Storage | Peak MiB | Input tok/s | Decode tok/s |
|---|---|---:|---:|---:|
| old | Single copy | 3790 | 7144.48 | 511.56 |
| new | Resident, compact vocabulary | 4398 | 9296.73 | 423.41 |
| reverse-new | Resident, compact vocabulary | 4398 | 9386.02 | 423.20 |
| reverse-old | Single copy | 3790 | 7133.13 | 512.52 |

All four runs agree on all 2048 output IDs. The resident plan loses
decode throughput in both orders. This rules out switching to that
profile by default for the joint throughput objective.

## CUPTI diagnostic runs

Each row is a separate traced run. First covers submission through
the last one-token response. Decode counts only deliveries after all
streams have started in the 64-token requests, normalized to four
outputs. Kernel is the union of activity intervals. Gap is time
uncovered by kernels, copies or sets, including client delays.
Per-symbol totals in the linked reports can overlap. Times are ms.

| Run | First | First kernel | First gap | Decode | Decode kernel |
|---|---:|---:|---:|---:|---:|
| [Single copy, 4600 MiB](4600.txt) | 37.30 | 35.08 | 2.22 | 7.98 | 7.26 |
| [Compact vocabulary, 4600 MiB](compact-trace.txt) | 28.27 | 26.30 | 1.97 | 9.58 | 8.92 |
| [Resident, 4642 MiB](4642.txt) | 28.71 | 26.42 | 2.29 | 9.74 | 9.02 |
| [Resident with 24 cached layers, 8192 MiB](8192.txt) | 28.47 | 26.41 | 2.06 | 8.01 | 7.28 |
| [vLLM 0.35.0](vllm.txt) | 29.72 | 24.26 | 5.46 | 9.18 | 9.13 |

Single-copy materialization kernels summed to 7.98 ms per input burst.
Uncached resident decode projections summed to 8.18 ms with compact
vocabulary and 8.17 ms without it. Packed projections took 6.39 ms
on single copy and 6.40 ms with all layers cached. This points to
the cost of projecting directly from plain BF16 during decode.
CUPTI adds overhead. The vLLM budget only enables sampling. These
diagnostics cannot qualify a speedup or establish accuracy parity.

## Reproduction

Follow the [CUDA 13 build](../activity/README.md#replay) for trace.so.
Use a fresh directory per run, an installed CLI for the selected profile
and the local checkpoint as SM. For vLLM omit --binary and use 4600.
For controls omit the three injection variables. For the compact run
set bf16_compact_vocab in the installed descriptor only.

```sh
T=replays/benchmarks/native_stock
P=extensions/dense-cuda/plain/plugin.json
dir=$(mktemp -d)
CUDA_INJECTION64_PATH="$out/trace.so" MUXRT_TRACE_DIR="$dir" MUXRT_TRACE_MEMORY=1 \
python "$T/client_burst.py" "$SM" "$dir/client.json" --sequence-profile "$P" \
    --seed 93624173 --width 4 --isolate-first --binary "$CLI" --budget-mib "$cap"
python "$T/burst_activity.py" "$dir" "$SM" "$P"
```

For the archived controls use the [panel check](../panel-restore/README.md#recheck)
with E set to this folder and the profile assertion changed to
`r['profile']==('resident' if name.endswith('new') else 'single-copy')`.
