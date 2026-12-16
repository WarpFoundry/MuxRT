# Calibrating a shared native deployment

Host bf6ded2c and CUDA workers 2e64da70 ran the BF16 checkpoints on one
RTX 5060 Ti. The deployment prewarmed both models, with four sessions
per model. The workload files use the same calibration prompts as
[the earlier placement study](../shared-placement/README.md). The long
model generates 64 tokens and the short model has a 24 ms first-output
target. The shared deployment was calibrated at 7100 MiB and resolved
again at 6800 MiB using the same cache. Each calibration trial still
measures one model in isolation.

* The restricted comparison used separate 2884 and 5328 MiB deployment
  files. Only the short model compared both storage profiles. Both
  models resolved to resident weights without an optional layout.
* Shared tuning used one deployment with both profile searches enabled.
  The long model selected single-copy weights with prefill-measured-256-28
  at 7100 MiB and the single-copy base at 6800 MiB. The short model kept
  resident weights. Both selected timing records matched their reports.
* A separate full search added the second long profile to the first
  procedure. It resolved to the same profiles, layouts and charges as
  shared tuning at both budgets. The two small JSON files record this
  resolution check. It was not a third throughput arm.

## Results

As in [the decode arrival experiment](../late-opening/README.md), four
one-token requests arrived after each of four long streams had produced
14 to 56 tokens. Each comparison ran four processes in ABBA order with
one warmup and eight measured bursts per process. Long time ends at the
last long response. Short latency starts at the delayed submission.
Each row pools 16 bursts.

| Budget MiB | Profile search | Mean long ms | Mean short ms | Sampled peak MiB |
|---|---|---:|---:|---:|
| 7100 | Restricted | 257.294 | 24.929 | 6396 |
| 7100 | Shared full | 225.272 | 24.723 | 6524 |
| 6800 | Restricted | 258.739 | 25.383 | 6396 |
| 6800 | Shared full | 225.553 | 24.900 | 6204 |

Throughput increased 14.21% and 14.71% against the restricted search.
The benefit comes from including more profile candidates. The new CLI
lets the operator reuse one budget and deployment for both calibrations.
At 7100 MiB the peak grew by 128 MiB. At 6800 MiB it fell by 192 MiB.
The 20 ms samples can miss transients. All output token IDs matched
across all eight processes. Every delayed burst missed the short target.
An isolated timing record cannot predict all waiting behind an active
decode step. These comparisons are internal to MuxRT.

## Replay

From the repository root, check the archived reports without a GPU.

```bash
T=replays/benchmarks/native_stock
ep=replays/evidence/agent-mix/joint-calibration
python "$T/check_joint_calibration.py" "$ep"
```

For a fresh shared run, set CLI to the native-chat release executable and
W to an empty absolute directory. Use the same installed CUDA plugins.
Keep the calibration workload JSON files and deployment in W. The pool
identifier comes from the device inventory. Both models use that pool.

```bash
export MUXRT_CACHE="$W/cache" MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference MUXRT_COOPERATIVE_YIELD=1
"$CLI" import "$HOME/models/Qwen3-0.6B" "$W/q" --max-sessions 4
"$CLI" import "$HOME/models/SmolLM2-1.7B-Instruct" "$W/s" --max-sessions 4
pool=$("$CLI" resolve "$W/q/deploy.json" | jq -r '. as $c | $c.compute_devices[.plans[0].compute[0]].pool_domain')
jq -n --arg pool "$pool" '{models:[{path:"q/package",device:"gpu",prewarm:true},{path:"s/package",device:"gpu",prewarm:true}],memory_limits_mib:{($pool):7100}}' >"$W/deploy.json"
for name in long short; do
  gzip -dc "$ep/$name.json.gz" > "$W/$name.json"
  "$CLI" tune "$W/deploy.json" "$W/$name.json" >"$W/$name-report.json"
done
"$CLI" resolve "$W/deploy.json" >"$W/auto.json"
jq '.memory_limits_mib |= map_values(6800)' "$W/deploy.json" >"$W/tight-deploy.json"
"$CLI" resolve "$W/tight-deploy.json" >"$W/tight-auto.json"
```

For the restricted control, use a separate cache and the individual
budgets above. Keep only the corresponding model entry in each deployment,
omit the workload model selector and omit compare_profiles for the long
model. Resolve both shared deployments against that cache to legacy.json
and tight-legacy.json. For the full-search control repeat long calibration
with compare_profiles enabled and resolve again. To compare the first
two strategies use the archived panel parameters below.

```bash
for budget in 7100 6800; do
  prefix=""
  if [ "$budget" = 6800 ]; then prefix=tight-; fi
  python "$T/shared_placement.py" "$CLI" "$W/${prefix}during.json" \
    --catalogs "$W/${prefix}legacy.json" "$W/${prefix}auto.json" \
    --models "$HOME/models/Qwen3-0.6B" "$HOME/models/SmolLM2-1.7B-Instruct" \
    --profiles extensions/dense-cuda/qk-norm/plugin.json extensions/dense-cuda/plain/plugin.json \
    --budget "$budget" --seed 20261225 --during-decode
done
```
