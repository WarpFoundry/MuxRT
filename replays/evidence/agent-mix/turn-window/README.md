# Cooperative prefill polling cadence

On an RTX 5060 Ti, one 3c5e9d46 host ran the same frozen 7100 MiB
deployment as the [late opening replay](../late-opening/README.md).
Only worker paths and hashes changed. The original dba13bd8 workers
checked every four layers. The 2e64da70 workers check every nonfinal
layer. Both had cooperative yield enabled without a timed slice.
The calibration, prompts, hardware, batch sizes and scheduling policy
were held constant within each comparison. The benchmark did not
recalibrate placements or change model weights.

Every process warmed up once. Four processes ran in ABBA order with
eight trials each. A long 960-token repeated prompt requested eight
output tokens. Four one-token requests arrived together after the
specified sleep. The client recorded the actual delay. Each row below
covers 16 trials. All durations are means in milliseconds.

| Arrival | Layers between checks | Handoff | Short group | Long request | Short within 24 ms |
|---|---:|---:|---:|---:|---:|
| 4 ms | 4 | 2.748 | 24.470 | 70.861 | 2/16 |
| 4 ms | 1 | 0.522 | 22.854 | 71.720 | 15/16 |
| 2 to 16 ms | 4 | 1.794 | 23.746 | 71.816 | 9/16 |
| 2 to 16 ms | 1 | 0.552 | 22.672 | 71.653 | 16/16 |

Handoff measures the host interval from publishing the signal until
the paused turn returns, including state save and transport. Short time
runs from the second client submission until the fourth reply. Long
time includes suspension and resumption. The fixed-delay comparison
reused seed 20261223 and includes a 27.029 ms short group on the new
worker. The second panel used seed 20261224 and delays of 2, 4, 6, 8,
10, 12, 14 and 16 ms. Its longest new-worker short group took 23.502 ms.
Both workers produced matching token IDs for every trial in each panel.
The sampled peak stayed at 6396 MiB. Sampling every 20 ms can miss spikes.

The control in quiet.json.gz removed the calibrated slack in both arms.
It retains polling and the same delayed traffic but sends no yield
signal. Mean uninterrupted prefill increased from 22.831 to 23.024 ms
and long completion from 70.369 to 70.630 ms. No short group met the
target in this control. This tradeoff applies to opt-in cooperative
prefill. Decode and the default configuration are unchanged.

## Reproduction

Use the two frozen catalogs auto.json and noauto.json from the late
opening replay in OLD. Set NEW to a separate directory and WORKER to
the absolute path of the new dense worker. Both plugin profiles use the
same executable. Set CLI, LONG and SHORT to the native-chat host and
the Qwen3-0.6B and SmolLM2-1.7B-Instruct checkpoints. Run from the
repository root. The last command alone checks the archived evidence.

```bash
T=replays/benchmarks/native_stock
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CACHE="$NEW/cache"
mkdir -p "$NEW/quiet"
digest=$(sha256sum "$WORKER" | cut -d' ' -f1)
for name in auto noauto; do
  jq --arg sum "$digest" --arg worker "$WORKER" \
    '(.plans[].release.worker)|=(.source=$worker|.sha256=$sum)' "$OLD/$name.json" > "$NEW/$name.json"
done
cp "$NEW/noauto.json" "$NEW/quiet/auto.json"
python "$T/prefill_handoff.py" "$CLI" "$NEW" "$LONG" "$SHORT" "$NEW/paired.json" --baseline "$OLD/auto.json"
python "$T/prefill_handoff.py" "$CLI" "$NEW" "$LONG" "$SHORT" "$NEW/paired-sweep.json" --baseline "$OLD/auto.json" --sweep
python "$T/prefill_handoff.py" "$CLI" "$NEW/quiet" "$LONG" "$SHORT" "$NEW/quiet.json" --baseline "$OLD/noauto.json"
for name in paired paired-sweep quiet; do gzip -nc "$NEW/$name.json" > "$NEW/$name.json.gz"; done
python "$T/check_turn_window.py" "$NEW"
python "$T/check_turn_window.py" replays/evidence/agent-mix/turn-window
```
