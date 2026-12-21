# Replay without projection pairs

MuxRT 19aee598, AxonMill 0802dbb, RTX 5060 Ti, CUDA 13, BF16.
The paired control uses the selected step-suite plan. The other two
plans remove parallel_linear and recompute scratch slots and diagnostic
bounds. The direct and replay plans differ only in decode_graph.
Other fusions remain enabled. This isolates projection pairing separately
from replay. The test does not simulate disabling every fusion.

Median client time in ms for the next 15 tokens after first ID. Each
cell pools eight requests per importer after six warmups per process.

| Workload | Plan | 16 | 128 | 512 | Peak MiB |
|---|---|---:|---:|---:|---:|
| SmolLM2 | Paired replay | 19.902 | 20.267 | 22.022 | 546 |
| SmolLM2 | Unpaired direct | 22.995 | 23.417 | 25.145 | 546 |
| SmolLM2 | Unpaired replay | 21.492 | 21.864 | 23.691 | 546 |
| Qwen3 | Paired replay | 53.708 | 54.229 | 57.756 | 1474 |
| Qwen3 | Unpaired direct | 56.595 | 57.126 | 60.612 | 1474 |
| Qwen3 | Unpaired replay | 55.373 | 55.873 | 59.438 | 1474 |

Keep pairing when available. Without pairing, replay reduced decode
latency at each length. First-token effects varied. All 288 timed
sequences matched within workload. Unpaired replay reproduced all 384
archived native answers per checkpoint on both imports. This internal
comparison leaves the external qualification gaps unchanged.

Run `python3 -B replays/evidence/graph-checkpoint/unpaired-graph/recheck.py`
from MuxRT. To repeat the experiment follow the [phase plan workflow](../graph-prefill/)
using the compressed plans here and the names native, direct, unpaired
in this order for replay.py. Run quality.py against step-suite for
unpaired. To regenerate the unpaired plan remove parallel_linear,
scratch_slots and diagnostic_rows from the selected plan and call
AxonMill prefix.prepare_memory with scratch packing and compact diagnostics
enabled against a fresh base import. Remove decode_graph for direct.
