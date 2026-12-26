# Choosing a plan by completed work · 26 December 2026

On a single GeForce RTX 5060 Ti 16 GiB (595.112.07), the plan with the
faster first step also had the lower total worker time in only 4 of 12
comparisons. Opening times were often very close. Across two runs all 48
unpinned requests selected the plan with the lower rolling median of
complete worker time.

| Qwen3.5 BF16 | Input tokens | Base work ms | Wide work ms | Automatic picks in repeat |
|---|---:|---:|---:|---|
| 0.8B | 16 | 46.96 | 42.61 | wide ×4 |
| 0.8B | 128 | 48.78 | 44.26 | wide ×4 |
| 0.8B | 512 | 59.56 | 54.32 | wide ×4 |
| 2B | 16 | 109.30 | 94.72 | wide ×4 |
| 2B | 128 | 111.48 | 96.66 | wide ×4 |
| 2B | 512 | 136.59 | 121.18 | wide ×4 |

[Initial run](initial.jsonl) includes medians and decisions.
[Repeat](repeat.jsonl) adds individual calibration times. Each row uses
one prompt from the [panel](../hyperflare-baseline/samples.json), repeated
with the same 12-token greedy budget. The host imports one checkpoint.
The base profile removes optional resident layouts. The wide profile
lets the device select among the original layouts. Both workers fit on
the card. The measurements use one request at a time and no disk priors.

For each input length, discard the first pinned request on each profile,
then alternate five more requests per profile. Compare the median of
the last five work durations per profile before each of four automatic
requests. Append the chosen profile's actual work time before the next
comparison. The script checks all 16 token sequences per case for equality.
It compares the two plans within MuxRT. No external engine or accuracy
suite was run here. The difference between layouts does not measure
scheduler overhead, concurrent throughput or end-to-end user latency.

Run from the repository root with a release host built with
`scheduler,decoder-chat`, matching hybrid CUDA plugins, Bash and jq.

```sh
for size in 0.8 2; do
  bash replays/benchmarks/decoder_panel/service-routing.sh \
    /path/to/bin/muxrt "$HOME/models/Qwen3.5-${size}B"
done
```

The design adapts the idea of ranking comparable measured work in
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/scheduler/cost.rs)
to independent MuxRT deployments. The dispatcher samples completed
single-request service across steps. It never runs an unrequested shadow
generation or assumes every request uses its entire output budget.
