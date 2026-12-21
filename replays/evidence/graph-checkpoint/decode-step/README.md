# Updating one executable per decoder step

RTX 5060 Ti, BF16, CUDA 13. The private probe at 15197112 captures
one decode token with current bindings, updates the same executable and
submits it before the CPU starts recording the next step. No prior
request's bindings are launched without a successful update. An incompatible
executable is discarded and instantiated again. The probe records rebuilds
and update counts. It has a fixed 15-step measurement window.

Repeat the [burst instructions](../decode-burst/) at that commit with
`--step` added to the Python command. Run the offline check from MuxRT
with `PYTHONPATH=. python3 -B replays/evidence/graph-checkpoint/decode-step/recheck.py`.
Each deployment runs both modes after six warmups, ONNX direct first and
Torch Export replay first. Each cell is a median over 16 requests, measured
at the client from the first ID through the last 15 IDs, in milliseconds.
All 192 measured sequences matched the frozen histories. All 1440 measured
step launches updated the executable without a rebuild after warmup.

| Workload | Input | Direct | Step replay | Time saved |
|---|---:|---:|---:|---:|
| SmolLM2 | 16 | 21.573 | 19.870 | 7.90% |
| SmolLM2 | 128 | 21.948 | 20.277 | 7.61% |
| SmolLM2 | 512 | 23.726 | 22.036 | 7.12% |
| Qwen3 | 16 | 55.404 | 53.806 | 2.88% |
| Qwen3 | 128 | 56.029 | 54.388 | 2.93% |
| Qwen3 | 512 | 59.534 | 57.892 | 2.76% |

## Production continuation checks

MuxRT e8ebb767 and AxonMill 6411a04. The production option has no
15-step restriction. For each checkpoint, use the 640-position exports
and extract the direct plan from the [original trial](../direct-history-suite/).

```sh
D=replays/evidence/graph-checkpoint
gzip -dc "$D/direct-history-suite/$S/trials.json.gz" | jq .plans.combined_contiguous > "$WORK/plan.json"
PYTHONPATH=. python3 -B "$D/decode-step/continuations.py" "$HOST" "$EXPORTS" "$WORK/plan.json"
```

For each model, all 56 requests matched across both imports, direct and
step replay, uninterrupted generation and four generation chunks.
Prompt lengths varied from 1 through 512. Each output has 65 IDs.
The two continuations reports retain a digest of the seven distinct
request outputs per workload. This is an internal comparison.
