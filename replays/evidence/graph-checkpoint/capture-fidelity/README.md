# Paired BF16 capture controls

AxonMill b3225c8, CUDA 13, RTX 5060 Ti, capacity 640. Compare the
checkpoint and reloaded Torch Export program at the last real prompt
position with identical right padding. A changed vector has at least
one different vocabulary score. A changed winner has a different
unrestricted argmax. Each checkpoint has 384 questions.

| Checkpoint | Changed vectors before / after | Changed winners before / after | Native correct before / after |
|---|---|---|---|
| SmolLM2-135M-Instruct | 371 / 0 | 6 / 0 | 44 / 44 |
| Qwen3-0.6B | 366 / 1 | 20 / 0 | 86 / 86 |

The new PT2 preserves FP32 operations through normalization and rounds
before applying the scale. Qwen3 row 138 still differs in 136168 scores,
with maximum absolute difference 0.40625. Both winners are token 35.
Input length also matters. Unpadded eager and padded eager disagree on
9 and 22 winners respectively. The capture comparison controls for shape.

The ONNX exports, including the Qwen3 external weights, stayed byte
identical. Both new imports reproduced the earlier native manifest
and passed the paired checkpoint weight audit. Native answers on both
imports matched the [archived native answers](../composed-suite/).
These controls do not execute ONNX in an independent backend. They
leave the earlier external quality failures unresolved.

## Replay

Run `python3 -B replays/evidence/graph-checkpoint/capture-fidelity/recheck.py`.
The inputs are the five frozen reports per checkpoint from composed-suite
and the same original labels as the [full panel control](../full-panel-control/).
For fresh exports run AxonMill's export_decoder at capacity 640 on
6145435 and b3225c8. Import the newer pair with decoder-v1 --fast-decode
using --graph for ONNX and --peer-graph for PT2. Audit both packages with
check_weights and --peer. Follow the capture fidelity section of
AxonMill docs/prefix-plan.md with the older exports first, then pass
the new exports and --pair-receipt. Use the native quality procedure
from [reserved-session](../reserved-session/) with each new pair.
