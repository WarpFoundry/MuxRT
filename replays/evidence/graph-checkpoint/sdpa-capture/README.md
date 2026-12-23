# Causal SDPA checkpoint capture

On one RTX 5060 Ti, AxonMill captured the original BF16 SDPA forward
and checked exact CPU logits at capacity 640 before serialization.
The planner was built during development of 889e7df before the final
KV repetition guard. The pair receipts preserve the binary hashes.
MuxRT used the host from decoder-forward-7ae3a710 with graph builder
updates and a CUDA worker rebuilt at 11485698. Both weight audits
matched [the earlier eager capture](../forward-capture/) byte for byte.

Build each checkpoint with decoder-v1 and the options below. Use the
output names smol-body and qwen-body under a fresh work directory.

```sh
--attention sdpa --capacity 640 --audit-weights --prefill-rows 512 \
--stream-turns 16 --compact-diagnostics --pair-projections \
--parallel-linear --fuse-residual-rms --fuse-rms-rotary
```

From the repository root run the [quality replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/forward-capture/quality.py)
with positional arguments HOST PANEL QWEN SMOL WORKDIR sdpa and the
repository on PYTHONPATH. Each row covers 384 prompts. The last column
compares the native output against the original CUDA SDPA forward.

| Checkpoint | MuxRT correct | CUDA SDPA correct | Torch vs ONNX disagreements | Native vs CUDA SDPA disagreements |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 44 | 45 | 0 | 9 |
| Qwen3-0.6B | 86 | 87 | 0 | 20 |

All native answers also matched the earlier eager capture. The same
native attention implementation serves both captures. The [archived
peer runs](../forward-suite/) still have correct answers missed by MuxRT.
This replay measured quality only. Release qualification remains open.
