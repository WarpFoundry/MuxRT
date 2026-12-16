# Alternating lengths under partial BF16 residency

On one RTX 5060 Ti, run SmolLM2-1.7B-Instruct with full BF16 reductions,
single-copy row storage and fixed attention views. Both comparisons use
the same native host. Each arm starts twice in ABBA order with private
empty timing caches. Each service handles 64 consecutive pairs of 263
and 320 input tokens, one generated token per request. The first 16 pairs
warm up the service. All answers, including warmup, must match within
each seed across both arms and both memory budgets.

The 4705 MiB configuration retains 23 of 24 attention layers. The last
layer restores the QKV matrix once per request. The panel comparison
uses the worker from 5947a861 and the incremental dispatcher from 12e736e3.
The 4193 MiB configuration retains seven layers. The direct comparison
uses 12e736e3 and b6d4eb75. Seven direct QKV launches cannot complete a
nine-sample comparison in one request.

Each archived run contains the per-request input length, output token,
client time in ns and service work in ms. The collector verifies the
timing file checksum before decoding the short projection table and
hashing the device UUID. For the panel comparison the archive retains
only the panel table. The checker examines site zero in both shape buckets.
Baseline timings were absent in both comparisons. All new panel workers
published four eligible timings per bucket followed by 51 reuses. All
new direct workers published three per bucket followed by 61 reuses.
The initial exact-shape check occupies one request per length.

| Path | Seed | Mean client ms | P95 client ms | Sampled peak MiB |
|---|---:|---:|---:|---:|
| Panel | 20261227 | 27.3001 → 27.3378 | 30.3951 → 30.5565 | 4526 → 4526 |
| Panel | 20261228 | 27.3037 → 27.3277 | 30.4415 → 30.5654 | 4526 → 4526 |
| Direct | 20261227 | 28.6804 → 28.5853 | 31.8252 → 31.7440 | 4014 → 4014 |
| Direct | 20261228 | 28.6489 → 28.6118 | 31.7082 → 31.7923 | 4014 → 4014 |

Each cell pools 192 measured requests per arm. P95 uses nearest rank.
The 20 ms sampling interval can miss short spikes. Neither comparison
establishes a repeatable tail latency gain. Random input IDs test
equivalence only and do not measure task accuracy or sustained decode.

## Reproduction

Run in the native stock benchmark environment with CUDA 13, cuBLAS,
CUTLASS and FlashInfer headers. Build each worker with
`extensions/dense-cuda/build.sh`. In the installed plain descriptor enable
`bf16_single_copy` and `bf16_prefill_cache`, set `bf16_reduction` to
`full` and leave the probe length unset. Import with four sessions.
Set the deployment's GPU memory limit to 4705 or 4193 MiB and resolve
once per budget. Check for prefill-attention-23 or prefill-attention-7
respectively. Point CATALOG at the resolved candidate file and OLD_WORKER
at the previous worker for that comparison. The replay changes only the
worker path and digest when running the older arm.

```sh
T=replays/benchmarks/native_stock
R=replays/evidence/agent-mix/bf16-matrix/alternate/interleaved-timings
python "$T/check_interleaved_timings.py" "$R"/*.json.gz
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
export MUXRT_COOPERATIVE_YIELD=1 MUXRT_POLICY=interactive
for seed in 20261227 20261228
do
    python "$T/interleaved_timings.py" "$HOST" "$CATALOG" "$OLD_WORKER" "run-$seed.json" --seed "$seed"
    python "$T/check_interleaved_timings.py" "run-$seed.json"
done
```
