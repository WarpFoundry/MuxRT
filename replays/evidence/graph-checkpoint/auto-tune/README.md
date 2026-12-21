# Automatic single-session decoder tuning

RTX 5060 Ti, SmolLM2-135M-Instruct BF16, installed decoder-memory-27138b8
host with current MuxRT graph worker and measurement builder at 23d13a6f.
The AxonMill working build leading to e882219 used the generated workload.
The committed optimizer replayed the archived policy. See sources.json for
the exact build hashes. No checkpoint or executable is included here.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --auto-tune --max-session-mib 128 --audit-weights \
  --bundle-runtime --output tuned
tuned/bin/muxrt generate tuned "The capital of France is" 12
D=replays/evidence/graph-checkpoint/auto-tune
"$OPTIMIZER" select-graph-v1 "$D/run-0.json.gz" --repeat "$D/run-1.json.gz" \
  --max-session-mib 128 --min-speedup 1 --require-top-scores --verify-policy "$D/policy.json"
```

The planner sized prefill at 512 rows and selected combined from six plans.
The selected and original plans matched on output hashes and ranked scores.
For each prompt length, pool both panels and launch orders and divide
the original median time by the selected median time (seven repeats per run).

| Import | First token 16 / 128 / 512 | Next 16 at 16 / 128 / 512 |
| --- | --- | --- |
| ONNX | 1.105 / 1.235 / 1.104 | 1.092 / 1.089 / 1.085 |
| Torch | 1.096 / 1.221 / 1.100 | 1.090 / 1.091 / 1.083 |

Synthetic prompts test internal plan selection. External engine comparisons
and task accuracy remain separate release requirements.
