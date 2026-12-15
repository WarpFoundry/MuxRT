# Preparing six plans before starting the service

The rc11 host from e93fbbeb used the same six imported packages as the
[rc10 service](../loading/README.md). The Linux x86-64 archive SHA-256
was `60266562d2710f1a1241fb3762834e1112f4f64a96f6afa3d626c48d82b366ec`.
On the RTX 5060 Ti 16 GiB machine the [first preparation](preparation.json)
took 110.71 s including local resolution and left about 20.6 GiB in
a new private store. The next preparation took 9.13 s including resolution.
All six plans transitioned from local to installed and stayed installed.
This moves copying and verification into deployment. Storage cost remains.

## Reproduction

Start with the [six-model deployment](../residency/README.md#reproduction)
and a fresh cache on disk. Use the same store for both service launches.
Time each command from process creation through exit. The receipt files
record seconds and the JSON array from each prepare call. Use a new
catalog path beside the deployment. Keep the original models in place.

```bash
T=replays/benchmarks/native_stock
BIN="$ARCHIVE/bin/muxrt"
export MUXRT_CACHE="$(mktemp -d "$PWD/prepare.XXXXXXXX")"
"$BIN" prepare "$DEPLOY/residency.json"
"$BIN" prepare "$DEPLOY/residency.json"
python3 "$T/residency.py" "$BIN" "$MODELS" "$JFK" "$REF" "$DEPLOY" > rotation.json
"$BIN" resolve "$DEPLOY/residency.json" > "$DEPLOY/resolved.json"
"$BIN" prepare "$DEPLOY/resolved.json"
python3 "$T/residency.py" "$BIN" "$MODELS" "$JFK" "$REF" "$DEPLOY" "$DEPLOY/resolved.json" > resolved.json
D=replays/evidence/agent-mix
python3 "$T/check_preparation.py" "$D/preparation" "$D/loading/empty.json"
```

## Service measurements

The [one-time resolve](resolved-time.json) took 7.96 seconds. Checking
all six installed releases from its saved catalog took 5.42 milliseconds.
That check neither loads weights nor rehashes installed files. Regenerate
the catalog when the trusted inputs, deployment or device change.

The first two service runs measured launch through the first snapshot
with five ready workers. We then added Linux process I/O counters and
repeated in reverse order. Each counter sums the service and live child
processes at a snapshot. Counts can vary during child exits. The first
Omni column includes eviction, loading and generation. It starts after
the initial requests to five resident models.

| Input in run order | Five ready (s) | First Omni (s) | Startup disk GB | First Omni disk GB |
|---|---:|---:|---:|---:|
| [Deployment](rotation.json) | 14.128 | 19.712 | — | — |
| [Saved catalog](resolved.json) | 4.764 | 2.750 | — | — |
| [Saved catalog](fixed-input.json) | 5.169 | 2.910 | 11.74 | 9.41 |
| [Deployment](live-input.json) | 12.959 | 3.222 | 28.54 | 9.41 |

To repeat the last two rows, rerun the two residency commands in reverse
order and save the outputs as fixed-input.json and live-input.json.
All four traces matched the rc10 worker hashes, grants, outputs and
residency states. Disk reads were measured only on the last two runs.
The 19.712 s outlier has no I/O trace. File cache and storage load were
uncontrolled. The saved catalog bypasses repeated deployment resolution.
These observations do not establish a reliable Omni latency improvement.
