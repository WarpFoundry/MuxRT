# Single-session decoder storage

RTX 5060 Ti, CUDA 13, BF16, AxonMill f7c7591. The same worker runs both
arms on the host from decoder-preview-719fa622. The only manifest change
is reserved_session in the graph prefix. The worker allocates one session
slot at load, seals the device pool at readiness and creates new logical
state on every lease. Scheduler reservations remain unchanged.

Peak process MiB and pooled client medians in ms for first ID / next 15.
ONNX ran native first and Torch Export ran reserved first. Each arm used
eight timed prompts per length per import. All 192 sequences across both
models agreed with their respective controls. A concurrent CPU build
overlapped part of the Qwen3 run. Use these results for memory and
correctness checks only. Latency varied in both directions.

| Checkpoint | Storage | Peak | 16 | 128 | 512 |
|---|---|---:|---|---|---|
| SmolLM2 | dynamic | 546 | 2.231 / 19.935 | 2.547 / 20.264 | 6.887 / 22.129 |
| SmolLM2 | reserved | 418 | 2.214 / 19.915 | 2.570 / 20.387 | 6.923 / 22.141 |
| Qwen3 | dynamic | 1474 | 4.509 / 53.876 | 7.426 / 54.531 | 18.630 / 58.061 |
| Qwen3 | reserved | 1378 | 4.586 / 53.886 | 7.322 / 54.421 | 18.504 / 58.012 |

Run `python3 -B replays/evidence/graph-checkpoint/reserved-session/recheck.py`
from MuxRT to check these files. To reproduce with the offline optimizer,
build two decoder-v1 pairs per checkpoint with capacity 640 and --audit-weights.
Use --fast-decode for native and --reserve-session for reserved.
Use [replay.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/replay.py) with native and reserved.
Use [quality.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/quality.py) pointing at composed-suite
and each reserved pair. All 384 answers per checkpoint on both imports
matched the archived native answers. External engines were not rerun.
The existing quality losses remain and the default build is unchanged.
