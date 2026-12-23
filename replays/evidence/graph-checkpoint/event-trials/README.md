# Native event proposals for dual-import decoding

AxonMill 233292d, MuxRT 8dedef3f, existing decoder-preview-smol host,
new sm_120 worker, RTX 5060 Ti. BF16, capacity 640, one request.
The native timing probe visited five single-row keys on each checkpoint
using combined_contiguous as the parent. Two keys on SmolLM2 qualified
for trial generation, adding six schedules to the ten ordinary candidates.
Qwen3 had no changes above the event threshold and measured ten plans.
No CUPTI collector was loaded.

Medians in milliseconds pool both imports, both orders and both panels
for input lengths 16, 128 and 512. These are internal first ID and next
16 ID measurements. Each row reports a complete plan.

| Checkpoint | Schedule | First ID | Next 16 |
|---|---|---|---|
| SmolLM2-135M-Instruct | combined_contiguous | 2.190 / 2.515 / 6.851 | 23.003 / 23.459 / 25.325 |
| SmolLM2-135M-Instruct | terminal_contiguous | 2.229 / 2.501 / 6.780 | 23.037 / 23.452 / 25.359 |
| SmolLM2-135M-Instruct | calibrated_terminal_contiguous (selected) | 2.210 / 2.495 / 6.814 | 22.430 / 22.857 / 24.734 |
| Qwen3-0.6B | combined_contiguous | 4.556 / 7.391 / 18.588 | 59.096 / 59.707 / 63.421 |
| Qwen3-0.6B | terminal_contiguous (selected) | 4.566 / 7.315 / 18.325 | 59.037 / 59.689 / 63.435 |

SmolLM2 continuation latency fell 2.5–2.6% versus the same terminal schedule.
First-token latency rose at 512. No cross-checkpoint gain is established.
Weight audits passed. Both imports reproduced all 384 prior native answers
per model from [direct-history-suite](../direct-history-suite/). That suite
supplies the archived reference answers. No external engine was rerun.

## Reproduce

Follow the earlier suite's export and audit instructions. For each pair use

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
  --peer-graph "$EXPORTS/decoder.pt2" --auto-tune --event-trials \
  --max-session-mib 128 --decode-first --output "$PAIR"
```

For quality use [the phase comparison script](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/quality.py)
with auto-tune-suite replaced by direct-history-suite and the two body
directories pointing at the paired builds. To verify the choices from
this directory without CUDA, run

```sh
set -e
for s in smol qwen; do
  "$OPTIMIZER" select-graph-v1 "$s-run-0.json.gz" --repeat "$s-run-1.json.gz" \
    --max-session-mib 128 --min-speedup 1 --require-top-scores --decode-first \
    --verify-policy "$s-policy.json"
done
```
