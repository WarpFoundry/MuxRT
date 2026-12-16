# BF16 projection selection at irregular row counts

MuxRT 818d25c9 adds a second optional CUTLASS tile to the CUDA direct
projection plan. The control is ce61d9b5. Both used the same release CLI,
CUDA 13, CUTLASS and FlashInfer activation headers, and RTX 5060 Ti.
The two workers use the same output arena. An additional candidate costs
a probe on the first eligible shape and three timed layer calls in the
comparison. The CUDA test in `replays/benchmarks/native_stock/bf16_short.cu`
checked 21,627 products across nine matrix geometries and three seeds
against full-reduction cuBLAS. Every BF16 bit and guard row matched.

## Fixed one-token requests

Times are mean client milliseconds until all rows produced their first
token. Both models used the original BF16 weights and KV, full reductions,
four slots of 1024 tokens, greedy sampling, inherited CPU affinity, no
pruning, no prefix reuse and no speculation. Each cell has 24 bursts.

| Width × input | Qwen3-0.6B old | New | vLLM 0.35.0 | SmolLM2-1.7B-Instruct old | New | vLLM 0.35.0 |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 96 | 4.919 | 4.860 | 7.228 | 11.292 | 11.030 | 14.690 |
| 1 × 160 | 6.575 | 6.536 | 8.865 | 15.585 | 14.867 | 18.783 |
| 1 × 224 | 7.669 | 7.523 | 10.432 | 20.192 | 19.734 | 23.713 |
| 1 × 288 | 8.277 | 8.326 | 12.155 | 22.270 | 22.251 | 28.683 |
| 1 × 320 | 10.280 | 9.297 | 12.292 | 24.738 | 24.717 | 28.586 |
| 1 × 512 | 13.415 | 13.343 | 16.564 | 38.205 | 38.096 | 41.995 |
| 4 × 72 | 9.006 | 9.042 | 13.983 | 23.441 | 23.393 | 31.443 |
| 4 × 80 | 10.823 | 10.086 | 14.016 | 25.957 | 25.801 | 32.723 |

For each row in order, take the three 512-token groups of the specified
width from `activity_trace.panel(model, 1)` and truncate each input to the
indicated length. Use `client_burst.service` with `fixed_tokens=1` and
`streamed`. Warm the complete schedule once and time four passes. Run
fresh processes in old/new/new/old order for each model, followed by two
vLLM runs per model. The same prompts repeat. Small differences and the
vLLM comparison can be sensitive to run order.

All 336 first tokens per model agreed across MuxRT builds. Against vLLM
all 336 matched on Qwen3 and 304 matched on SmolLM2. These are unlabeled
prompts. This test does not measure decode or prove task accuracy.

## Four-way labeled Qwen3-0.6B replay

Run from the repository root with the [shared client environment](../../four/refresh/shared-client/README.md)
and the new worker. Set Q06 to the original checkpoint directory and CLI
to the installed executable. The four compressed reports here contain
the raw arrival times, token IDs, file hashes, schedule digest, runtime
settings and 20 ms NVML process-group samples. The host enforces the
specified MuxRT planning budget. The client checks the sampled peak for
both services. Short-lived allocations may fall between samples.

```sh
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix/alternate
for tag in bf16-vllm bf16-muxrt bf16-reverse-muxrt bf16-reverse-vllm; do
    opts=()
    if [[ "$tag" == *-muxrt ]]; then opts=(--binary "$CLI"); fi
    python "$T/client_burst.py" "$Q06" "$OUT/$tag.json" --stream --isolate-first --budget-mib 8192 "${opts[@]}"
done
python "$T/check_client_burst.py" "$E" "$Q06" bf16 --stream --isolate-first --budget-mib 8192
```

In the two orders, MuxRT input throughput over isolated first-output
requests improved by 12.54% and 12.33% over vLLM. Streaming decode after
the last first token improved by 8.72% and 8.29%. Both engines solved
the same 24 of 64 tasks in both orders. Seventeen sequences differed
over all 64 tokens, one before EOS. MuxRT used the resident profile with
28 layers of cached projections. Sampled peaks were 2542 MiB for MuxRT
and 2068 MiB for vLLM. The replay checker accepts positive gains and
retention within budget. **The project gate still fails** on decode
throughput and relative peak memory.

### Lower memory budget with two-core placement

Repeat the four runs with `MUXRT_CPU_PLACEMENT=pair` and replace the
budget with 2068 MiB, the sampled vLLM peak in the preceding comparison.
The placement setting applies only to MuxRT. The vLLM process inherits
the normal CPU mask in both comparisons. This changes two variables and
cannot isolate the effect of placement or the effect of cache size.

```sh
python "$T/check_client_burst.py" "$E/low" "$Q06" bf16 --stream --isolate-first --budget-mib 2068
```

The host selected single-copy storage. The two orders yielded input
gains of 3.20% and 2.79% and decode gains of 22.27% and 20.06% over
fresh vLLM runs. Sampled peaks were 1742 MiB for MuxRT and 2068 MiB
for vLLM. All 4096 MuxRT token IDs in each order matched the preceding
resident run. Both engines again solved the same 24 tasks. The 10%
input target remains open. Results from different configurations
cannot be combined to pass the project gate.

### Packed opening within the two-span workspace

With the same 2068 MiB budget and pair placement, the single-copy
profile can share projections across four fresh prompts when their
combined length fits 2048 rows. The labeled panel alternates groups
of 1155 and 1745 rows. It previously needed two passes per burst.
Reimport with four sessions after rebuilding both the host and worker.
The first vLLM report was collected before rebuilding the host to
accept the packed profile. The reverse order used a fresh vLLM process.

| Metric | MuxRT first comparison | vLLM first comparison | MuxRT reverse | vLLM reverse |
|---|---:|---:|---:|---:|
| Isolated input tokens/s | 38067 | 34881 | 38021 | 35131 |
| Streaming decode tokens/s | 1146 | 937 | 1146 | 939 |
| Mean first token ms | 38.00 | 34.87 | 37.96 | 36.86 |
| P95 first token ms | 45.27 | 50.34 | 45.11 | 51.28 |
| Sampled peak MiB | 1742 | 2066 | 1742 | 2068 |
| Correct out of 64 | 24 | 24 | 24 | 24 |

The relative gains were 9.13% and 8.23% on isolated input, 22.31% and
22.07% on decode. Both orders retained every baseline success. MuxRT
matched every output token in the corresponding previous low-memory run.
Compared with the earlier per-pair policy, mean first-token latency rose
from about 29.5 to 38 ms while P95 fell from about 47.5 to 45.2 ms.
The isolated input rate still falls short of the 10% target.

```sh
python "$T/check_client_burst.py" "$E/packed" "$Q06" bf16 --stream --isolate-first --budget-mib 2068
```

The four-session CUDA test on both Qwen3-0.6B and SmolLM2-1.7B-Instruct
compared solo and packed completions. At 2048 total rows all four
requests shared a forward pass. At 2049 the first three shared the
opening and the last ran separately. Requests of 700 rows each ran
in pairs. These checks use pinned single-copy storage.
