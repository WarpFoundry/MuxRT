# Shared prefill threshold on RTX 5060 Ti

MuxRT 73b6eab0 and AxonMill 3a91d2f. Follow [shared prefill](../shared-prefill/)
using capacity 640, ONNX with a Torch export peer and the same single-request
BF16 settings. Use all four fusion flags for both models. For gated, add
`--linear-min-rows 128` to shared. Run [replay.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/replay.py)
with the ordered names `native shared gated`. Times below pool 8 samples per
frontend per length, reversing plan order on PT2. Each entry is median
milliseconds to first token / next 15 tokens. No generated IDs changed on
the 24 measured prompts per workload.

| Workload | Input | Native | Shared | Shared with threshold |
|---|---:|---:|---:|---:|
| SmolLM2 | 16 | 2.190 / 22.471 | 2.171 / 22.361 | 2.127 / 22.284 |
| | 128 | 2.557 / 22.703 | 2.495 / 22.667 | 2.614 / 22.667 |
| | 512 | 6.881 / 25.262 | 6.078 / 25.319 | 6.077 / 25.229 |
| Qwen3 | 16 | 4.552 / 55.625 | 4.601 / 55.587 | 4.504 / 55.694 |
| | 128 | 7.290 / 56.289 | 6.610 / 56.282 | 6.734 / 56.255 |
| | 512 | 18.576 / 59.880 | 18.013 / 59.831 | 18.029 / 59.918 |

The long-input benefit comes from the existing shared path. At 128 and
512 both shared plans execute the same path. Timing differences there
include run variation. Both increase peak memory by 12 MiB over native.
The threshold remains optional. The measured selector still rejects
increased peak memory.

Separate CUPTI runs using AxonMill graph_activity.cpp and graph_profile.stream_ids
sent IDs 0 through length minus one and requested three tokens. At 127
rows (ONNX), 128 (PT2), and 513 (ONNX), restore_projection launch counts
were 0/90/90 for SmolLM2 and 0/84/84 for Qwen3. The one-row tail and
decode steps required no extra restores.

Run [quality.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/quality.py) with body paths pointing to
gated and references from [decoder-runtime-suite](../decoder-runtime-suite/).
Both imports matched all 384 [native answers](../session-cache/) per model.
The prior lost peer-correct questions remain. No new peer timings were taken.
