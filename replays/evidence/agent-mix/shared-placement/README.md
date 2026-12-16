# Shared placement and foreground latency on one RTX 5060 Ti

One native-chat executable built at 91586452 executed every catalog with
the dba13bd8 CUDA plugins. All requests used BF16. Each service prewarmed
Qwen3-0.6B and SmolLM2-1.7B-Instruct on one 7100 MiB pool. Every burst sent
four 64-token generations to the former and four one-token requests to
the latter together in one JSON array, long requests listed first. We
discarded one warmup burst per process. Each comparison used four new
processes in ABBA order, eight measured bursts per process, seed 20261219.
All output token IDs matched across all 12 processes.

## Results

Mixed time ends at the last delivery across all eight requests. Short
time ends when all four one-token requests have returned. Both start at
the client write. Each row pools 16 bursts. Throughput change compares
equal work divided by summed mixed time within each pair. Device memory
samples at 20 ms intervals may miss transient peaks.

| Comparison | Placement | Short priority | Mean mixed ms | Mean short ms | Short over 24 ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Resolver | Local | 0 | 260.528 | 27.712 | 16 | 6396 |
| Resolver | Joint | 0 | 230.453 | 35.054 | 16 | 6332 |
| Target | Joint | 0 | 230.512 | 35.043 | 16 | 6332 |
| Target | Latency | 0 | 257.714 | 27.566 | 16 | 6396 |
| Priority | Latency | 0 | 259.526 | 27.687 | 16 | 6396 |
| Priority | Latency | 2 | 259.816 | 21.603 | 0 | 6396 |

1. The earlier resolver from 38e0a913 kept both resident profiles with
   no optional layout. The joint resolver selected single-copy storage
   for the short model, freeing 673 MiB of resident charge. It spent
   636 MiB on row-cache-28 for the long model. The isolated short
   calibration increased from 21321 to 28695 us while long completion
   fell from 243893 to 212407 us. Mixed throughput rose **13.05%** at
   the expense of short latency. Both resolvers read the same reports.
2. After observing the slowdown we tried a 24000 us first-output target
   for the short workload. This lies between the two initial isolated
   short times. Recalibration included opening trials. The resolver
   restored both resident profiles without optional layouts. Throughput
   fell 10.55% against joint placement. Isolated calibration at 21017 us
   did not account for waiting behind the long model.
3. With the exact same latency catalog, explicitly raising short priority
   from 0 to 2 brought the worst short burst to 22.490 ms. Throughput
   changed by −0.11%. This was a client setting. The engine does not
   infer priority from a calibration target.

These are closed-loop bursts with fixed roles. They do not establish
sustained open-loop latency guarantees. Long calibration deliberately
covered the resident profile alone to exercise contention. An exploratory
run allowing both long profiles at the same budget selected single-copy
with prefill-measured-256-28 for the long model and resident storage for
the short model. No claim is made that the restricted candidate set
maximizes throughput across all profiles.

## Reproduction

Check the compressed raw streams and selected calibration records from
the repo root.

```bash
T=replays/benchmarks/native_stock
python "$T/check_shared_placement.py" replays/evidence/agent-mix/shared-placement
```

For a fresh run, set cli and old to the new and earlier executables,
j to an empty absolute directory, and model and sm to the two checkpoint
directories. Use the same installed plugins. Recalibration may change
the choices. The checker expects the assignments recorded here.

```bash
ext=extensions/dense-cuda
export MUXRT_CACHE="$j/cache" MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
export PYTHONPATH="$T:$PYTHONPATH"
python - "$cli" "$j" "$model" "$sm" <<'PY'
import sys
from pathlib import Path
from profile_layouts import prepare, calibrate
cli, j, q, s = map(Path, sys.argv[1:])
for m, root, p, b, n in [(q,j/'q','qk-norm',2884,64),(s,j/'s','plain',5328,1)]:
    dep = prepare(cli,m,b,root)
    calibrate(cli,dep,Path('extensions/dense-cuda')/p/'plugin.json',m,root,n,single_profile=n==64)
PY
jq -s ' {models:[.[0].models[0]+{path:"q/package",prewarm:true},.[1].models[0]+{path:"s/package",prewarm:true}],memory_limits_mib:(.[0].memory_limits_mib|map_values(7100))}' "$j/q/deploy.json" "$j/s/deploy.json" >"$j/deploy.json";
"$old" resolve "$j/deploy.json" >"$j/old.json"
"$cli" resolve "$j/deploy.json" >"$j/new.json"
python "$T/shared_placement.py" "$cli" "$j/replay.json" --catalogs "$j/old.json" "$j/new.json" --models "$model" "$sm" --profiles "$ext/qk-norm/plugin.json" "$ext/plain/plugin.json" --budget 7100 --seed 20261219
jq '.batches[0].first_output_target_us=24000' "$j/s/work.json" >"$j/s/target.json"
"$cli" tune "$j/s/deploy.json" "$j/s/target.json" >"$j/s/target-report.json"
"$cli" resolve "$j/deploy.json" >"$j/target.json"
python "$T/shared_placement.py" "$cli" "$j/latency.json" --catalogs "$j/new.json" "$j/target.json" --models "$model" "$sm" --profiles "$ext/qk-norm/plugin.json" "$ext/plain/plugin.json" --budget 7100 --seed 20261219
python "$T/shared_placement.py" "$cli" "$j/priority.json" --catalogs "$j/target.json" "$j/target.json" --prioritize-short --models "$model" "$sm" --profiles "$ext/qk-norm/plugin.json" "$ext/plain/plugin.json" --budget 7100 --seed 20261219
```

## Automatic ordering with the same latency placement

The native-chat host at 250133fa reused the latency calibration above
with the same workers and memory budget. Its short model had 2983 us of
estimated waiting time before risking a miss (24000 minus 21017 us).
Both catalogs used both resident profiles, without optional layouts.
The control removed only `opening_slack_us`. Neither client sent priority
overrides. The replay used seed 20261221 with the same ABBA protocol
and a fresh panel. All output IDs matched across these four processes.

| Waiting budget hint | Mixed mean ms | Short mean ms | Short max ms | Short over 24 ms | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Removed | 259.711 | 27.802 | 29.546 | 16/16 | 6396 |
| From calibration | 256.439 | 21.398 | 22.467 | 0/16 | 6396 |

Mixed throughput changed by +1.28% in this sample. The key observation
is short latency under equal client priorities. The comparison exercises
simultaneous arrivals and warm queues. It does not test a short request
arriving during a long GPU turn. The earlier 13.05% throughput change
used a different placement and cannot be added to this result.

After the target calibration above, use the updated host for both arms.
The checker also audits this fourth comparison in the archived reports.

```bash
"$cli" resolve "$j/deploy.json" >"$j/auto.json"
jq 'del(.plans[].opening_slack_us)' "$j/auto.json" >"$j/noauto.json"
python "$T/shared_placement.py" "$cli" "$j/slack.json" --catalogs "$j/noauto.json" "$j/auto.json" --models "$model" "$sm" --profiles "$ext/qk-norm/plugin.json" "$ext/plain/plugin.json" --budget 7100 --seed 20261221 --compare-slack
```
