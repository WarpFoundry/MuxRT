# Direct and exported checkpoint replay

On 2026-12-23 the installed AxonMill 0.1.0 wheel exported Qwen3.5-2B
with `hybrid-bundle` at capacity 1024. [Both graph digests](export2.json)
and the resulting text checkpoint are recorded. On an RTX 5060 Ti the
MuxRT 0.2.0 decoder archive reproduced all 384 choices and log probabilities
from the [direct run](../direct-2b-4b/local2.json), scoring 131/384.
All 480 generated IDs and log probabilities matched on the timing inputs.
The original 0.2.0 package guide predates this additional check.

## Decode time

The diagnostic used `decode-stages.sh` with the first separate service round,
a direct import, context 1024 and one session. All 30 responses per model
matched the recorded IDs and scores. The table shows medians in milliseconds
for the last 15 steps. The stream column measures the CUDA stream interval
in an instrumented replay. The two service columns come from the original
uninstrumented runs.

| Model | Input | MuxRT stream | MuxRT service | Hyperflare service |
|---|---:|---:|---:|---:|
| [2B](stages2.json) | 16 | 142.38 | 142.72 | 143.19 |
| 2B | 128 | 142.52 | 142.97 | 143.24 |
| 2B | 512 | 144.49 | 143.77 | 143.43 |
| [4B](stages4.json) | 16 | 339.38 | 339.80 | 312.23 |
| 4B | 128 | 339.84 | 340.08 | 312.45 |
| 4B | 512 | 342.50 | 342.07 | 312.90 |

These intervals overlap and come from separate runs. Subtraction cannot
isolate host overhead. On 4B the CUDA interval alone exceeds the peer's
service time by over 27 ms at each length. Investigate device execution
before changing the scheduler. The [original verdict](../direct-2b-4b/)
still applies. Run `bash recheck.sh` here to compare archived outputs.
