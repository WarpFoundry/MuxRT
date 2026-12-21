# Hardware timing proposals with graph replay

RTX 5060 Ti, BF16, one session, capacity 640, 16 turns. Both arms use
the same MuxRT worker from decoder-preview-eb185542. Its digest differs
from the [last external suite](../composed-suite/). That suite supplies
the protected plan digest, manifest, weights and native answer IDs.
No external engine was rerun.

## Automatic comparison

AxonMill 696cfd9, with the final extension for transferring to reserved
cuBLAS siblings added after the native runs. The final optimizer
reproduces both decisions. Run the [session comparison](../session-search/)
with --event-trials --decode-first in place of --linear-provider and
--linear-min-rows. Keep --reserve-session and the protected plan.
Both models retained combined_graph. SmolLM2 contributed one eligible
schedule. Its holdout decode medians fell from 19.858 / 20.178 / 22.075
to 19.009 / 19.468 / 21.221 ms but first-ID comparisons regressed.
Qwen3 contributed no eligible timing changes.

## Separate test with packed native decode and cuBLAS prefill

Use the [packed prefill plan](../graph-prefill/) with reserved_session
enabled. Where the event proposal is present, apply its single-row
linear_dispatch with compete_plans.dispatch_trials. The resulting
body.json.gz files are fixed trial plans. Use the graph-prefill import,
audit, timing and quality procedure with native and body in that order
on ONNX, reversed on Torch Export. Use composed-suite as the answer
reference. Both imports preserved all 384 native answers on each model
and all timed sequences. The earlier quality gaps remain.

Medians in ms over 16 requests per length, pooling both imports.
Peak is measured worker memory. Resident is the declared device budget.

| Model | Plan | First ID at 16 / 128 / 512 | Next 15 at 16 / 128 / 512 | Peak MiB | Resident MiB |
|---|---|---|---|---:|---:|
| SmolLM2 | Native | 2.170 / 2.502 / 6.844 | 19.861 / 20.312 / 22.055 | 546 | 705 |
| SmolLM2 | Combined trial | 2.106 / 2.388 / 5.813 | 19.078 / 19.452 / 21.216 | 494 | 781 |
| Qwen3 | Native | 4.573 / 7.428 / 18.619 | 53.766 / 54.282 / 57.849 | 1474 | 1586 |
| Qwen3 | Combined trial | 4.072 / 5.864 / 17.087 | 53.805 / 54.279 / 57.855 | 1710 | 1922 |

The combined trial improved first-ID latency across both workloads.
Only SmolLM2 showed a material decode gain. Qwen3 paid an extra 236 MiB
at peak. Keep this combination optional. These fixed trials do not
qualify a release or change the default.

Run `python3 -B replays/evidence/graph-checkpoint/replay-events/recheck.py "$OPTIMIZER"`
to verify the decisions and recompute the table.
