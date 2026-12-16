# Repeated foreground requests during BF16 decode

One RTX 5060 Ti, one 7100 MiB pool, interactive policy and cooperative
yield enabled. Qwen3-0.6B and SmolLM2-1.7B-Instruct use the same prewarmed
resident profiles across all runs. Both use unmodified weights and BF16
execution with full reduction. No speculation, pruning or quantization was
added. Each process discards one warmup and measures eight trials. Each trial
starts four 64-token background requests. Each of eight foreground bursts
adds four equal-priority one-token requests after all four streams reach
the designated token count. A burst ends at its last client delivery.
This is a closed-loop test, with arrivals tied to background progress.

Each comparison starts fresh services in ABBA order. Values below pool both
runs per arm. P95 uses nearest rank over 128 groups. Background throughput
uses 4096 generated tokens divided by summed client time through the last
background response, including foreground work. Sampled process-group peak
was 6396 MiB across all twelve processes. The 20 ms interval can miss spikes.
All token IDs matched within each workload.

| Report | Change | Groups within 24 ms | Mean / P95 ms | Background tokens/s |
|---|---|---:|---:|---:|
| worker | Original graph | 0 | 24.860 / 25.729 | 627.31 |
| worker | Two graph segments | 71 | 23.685 / 25.698 | 624.54 |
| margin | Original wait budget | 76 | 23.541 / 25.321 | 626.30 |
| margin | 10% delivery reserve | 124 | 22.788 / 23.506 | 625.89 |
| holdout | Previous release | 1 | 24.903 / 25.769 | 624.31 |
| holdout | Combined changes | 125 | 22.843 / 23.580 | 623.99 |

The worker comparison fixes the scheduler at 59bc0222. The margin experiment
fixes the worker at 61fb809b and tests the 10% heuristic before moving it
into the interactive policy. Both use seed 20261225 and start at token 4,
then every eight tokens. The holdout compares the 6abf0f53 scheduler and
original worker with a1d674a0 and the split worker on seed 20261226,
starting at token 6. The new worker paused 127 times in that arm.
Three groups missed the target. Two followed a pause and the longest took
29.228 ms, including 24.554 ms inside the foreground turn. The third
followed an uninterrupted decode. These results do not guarantee a deadline.

## Replay

Run from the project root using the native stock benchmark environment.
Use two resolved catalogs differing only in the worker release paths and
hashes. Keep the original tuning report fixed when replacing the worker.
For calibration follow the [shared placement setup](../README.md) with
seed 93624173, four requests per model, a 24000 us first-output target
on both tuning batches, and 64 and 1 output tokens respectively. Tune the
long deployment with one profile and compare profiles on the short one.
The observed waiting budgets were 17528 and 3325 us.

```sh
T=replays/benchmarks/native_stock
r=replays/evidence/agent-mix/shared-placement/sustained
python "$T/check_sustained_openings.py" "$r/worker.json.gz" "$r/margin.json.gz" "$r/holdout.json.gz"
export MUXRT_COOPERATIVE_YIELD=1 MUXRT_POLICY=interactive
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
python "$T/sustained_openings.py" "$OLD" "$NEW" "$CATALOG" "$QWEN" "$SMOL" result.json \
    --alternate "$SPLIT_CATALOG" --seed 20261226
python "$T/check_sustained_openings.py" result.json
python extensions/dense-cuda/tests/decode_handoff.py "$SPLIT_CATALOG"
```

The last command uses a controlled hint page, cancels siblings, reuses a
slot and resumes in reversed order. It passed on both models with separate
and captured readbacks. The fixed allocator's used bytes were unchanged.
