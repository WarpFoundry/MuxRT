# Continuation budget and foreground contention

We reused the [shared calibration](../joint-calibration/README.md)
on one RTX 5060 Ti at 7100 MiB. The short model's first-output target
was 24000 us and its isolated first output took 21056 us. We passed the
remaining 2944 us to the four-request long workload as
`batches[0].continuation_target_us`. The short timing record stayed
unchanged. Cooperative yield was enabled in both arms.

Six candidate P95 turn times were 3991, 3551, 3546, 3572, 3596 and
3429 us. None satisfied the target. The 3429 us candidate required
2749 MiB of resident charge for the long model alongside 4626 MiB for
the short one, already over budget before workspace. With 7100 MiB
the resolver selected the single-copy base instead of the previous
prefill-measured-256-28 layout. Its measured P95 exceeded the waiting
budget by **602 us**. The risk record retains the peer model name after
checking the full plan ID against the deployed peer. This is an estimate
for a full turn. It is not an end-to-end latency percentile.

Each client submitted four one-token requests while four 64-token
streams were active, after token 14 through 56 in steps of six. Each
panel used ABBA order, one warmup per process and eight measured bursts.
The initial build included the ranking change. Host 18c9107c added
the resolver warning for the second panel. The worker build was
2e64da70 throughout. All generated token IDs matched within each panel.

| Seed | Long layout | Mean short ms | Mean long ms | Within 24 ms | Sampled peak MiB |
|---|---|---:|---:|---:|---:|
| 20261226 | Previous | 24.734 | 226.043 | 0/16 | 6524 |
| 20261226 | Turn budget | 24.927 | 227.561 | 0/16 | 6204 |
| 20261227 | Previous | 24.523 | 225.447 | 0/16 | 6524 |
| 20261227 | Turn budget | 24.312 | 226.784 | 1/16 | 6204 |

The warning identified real contention. Neither panel established a
reliable short-latency improvement. The new placement saved 320 MiB
of sampled peak memory while long completion increased slightly. The
previous placement used an earlier calibration pass, so timing noise
can also influence the choice. No external engine comparison is implied.

## Replay

Run the archive audit from the repository root.

```bash
T=replays/benchmarks/native_stock
python "$T/check_continuation.py" replays/evidence/agent-mix/continuation-budget
```

For a fresh run, start with the shared calibration recipe at 7100 MiB.
Set W to that deployment directory, CLI to the updated native-chat
binary and keep the same cache and installed plugins. Retain the original
short report and use a separate workload file for the modified long job.
Fresh measurements can select different layouts.

```bash
"$CLI" resolve "$W/deploy.json" >"$W/previous.json"
slack=$(jq -er '.plans[1].opening_slack_us.generate' "$W/previous.json")
jq --argjson us "$slack" '.batches[0].continuation_target_us=$us' "$W/long.json" >"$W/turn.json"
"$CLI" tune "$W/deploy.json" "$W/turn.json" >"$W/turn-report.json"
"$CLI" resolve "$W/deploy.json" >"$W/selected.json"
jq '.plans[1].options.muxrt_resolution.opening_contention' "$W/selected.json"
for seed in 20261226 20261227; do
  python "$T/shared_placement.py" "$CLI" "$W/$seed.json" \
    --catalogs "$W/previous.json" "$W/selected.json" \
    --models "$HOME/models/Qwen3-0.6B" "$HOME/models/SmolLM2-1.7B-Instruct" \
    --profiles extensions/dense-cuda/qk-norm/plugin.json extensions/dense-cuda/plain/plugin.json \
    --budget 7100 --seed "$seed" --during-decode
done
```
