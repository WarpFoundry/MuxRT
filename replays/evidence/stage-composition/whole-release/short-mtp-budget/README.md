# Short generation turns on a dedicated and a shared GPU

Two Qwen3.5-0.8B MTP packages on one RTX 5060 Ti used the same model files and fixed grants (5,258 MiB GPU, 4,096 MiB host). Each service start replayed the same 48 inputs, up to 64 new tokens, at batch one with four untimed warmups. The candidate ran first and last in four independent starts. All 192 output sequences matched the frozen reference. Each start used 1,116 verifier rounds and accepted 1,908 of 3,276 draft tokens. Only the package's round and time limits changed. [Package and controller identities](profiles.json) · [Candidate manifest](muxrt_model.json)

| Package limit | Decode tok/s | Whole-request tok/s | Decode slices per start | Cancellation receipt P95 | Next response P95 |
|---|---:|---:|---:|---:|---:|
| 12 rounds / 96 ms | 351.18 | 317.32 | 108 | 8.69 ms | 60.95 ms |
| 32 rounds / 256 ms | 352.52 | 318.41 | 51 | 9.24 ms | 60.68 ms |

Each rate pools both matching starts. Both candidate starts exceeded the previous individual or suite highs of 351.817 decode and 317.982 request tok/s. The separate cancellation crossover used 16 arrivals per arm. [Per-start rates, verification counts and cancellation timings](summary.json)

## Four simultaneous task types

Each of four additional service starts loaded generation, Whisper, BGE and a decision model. The scheduler granted a 42 ms step budget. Six coincident arrivals per role per start requested 128 generated tokens with a 120 ms audio target. Both arms matched isolated outputs, exact generated tokens, decisions and embedding vectors. Both retained all four fixed grants.

| Package limit | Generation tok/s while active | Generation P95 | ASR P95 | Embedding P95 | Decision P95 | Audio misses |
|---|---:|---:|---:|---:|---:|---:|
| 12 rounds | 337.77 | 409.91 ms | 55.83 ms | 33.62 ms | 33.92 ms | 0/12 |
| 32 rounds | 334.05 | 420.18 ms | 87.06 ms | 33.67 ms | 34.05 ms | 0/12 |

The 32-round profile is qualified for dedicated short generation. Retain the shorter profile for this latency-sensitive mixed workload. Each nearest-rank P95 is the slowest of twelve observations. The two candidate starts had maximum audio delays of 52.20 and 87.06 ms. In the latter request, 52.41 ms went to ASR dispatch and 22.66 ms elapsed between turns. [Mixed timings](mixed.json) · [Request and scheduler traces](mixed-trials.json.gz)

Use the [short-panel replay instructions](../short-turns/README.md). For contention run the [four-model harness](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/mixed.py) with each generator package and identical peer packages, using `--package-default --coincident-arrivals --step-slice-ms 42 --response-target-ms 120`. Enable cooperative yields in both cases. Recalculate verification, throughput and cancellation results from the repository root.

```sh
root=replays/evidence/stage-composition/whole-release
p="$root/short-mtp-budget"
python3 -m replays.benchmarks.stage_composition.turn_comparison "$root/draft-cache/combined/08b-short.jsonl.gz" \
    "$p/cancellations.json.gz" --control "$p"/*-control.jsonl.gz --candidate "$p"/*-candidate.jsonl.gz --match-verification
```
