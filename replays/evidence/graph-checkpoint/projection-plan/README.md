# Projection plan and CUDA storage separation

MuxRT 8805e74c on RTX 5060 Ti, CUDA 13, BF16. The comparison uses the
2b25b545 preview host and its worker as control. Build the new worker
from this commit with MUXRT_GRAPH_ARCH=sm_120. No external engine was
rerun. These results cover the loader refactor only.

For each checkpoint the installed control and a private copy with
the replacement worker imported the original and bounded prefill
[plans](../independent-branches/) from both ONNX and Torch Export.
All eight comparisons matched byte for byte on deploy.json, mapping.json,
package/muxrt_model.json and package/weights.bin. The script asserts
equality before saving one set of hashes per comparison. It also checks
the 16 generated IDs for input lengths 16, 128 and 512. The larger
bounded plan exercises both shared and copied prefill storage.

On the [text-checks](../text-checks/) deployments, all generated IDs
matched across both imports and workers. The replacement reproduced
both 384-question native answer vectors in forward and reverse order.
Median times in milliseconds for 15 continuation steps pool both imports
after six warmups per arm. ONNX ran control first and Torch Export ran
replacement first.

| Workload | Input | Control | Replacement |
|---|---:|---:|---:|
| SmolLM2 | 16 | 19.014 | 19.016 |
| SmolLM2 | 128 | 19.469 | 19.474 |
| SmolLM2 | 512 | 21.128 | 21.140 |
| Qwen3 | 16 | 53.734 | 53.739 |
| Qwen3 | 128 | 54.262 | 54.268 |
| Qwen3 | 512 | 57.757 | 57.768 |

Run the offline check from the repository root.

```sh
D=replays/evidence/graph-checkpoint
python3 -B "$D/projection-plan/recheck.py"
```

For a fresh run, use a disposable WORK directory. Use the restore loop
in [the earlier probe](../stream-weights/) with the original installation.
Keep the source tree unpatched. Copy the original installed worker to
WORK/control. Supply the original frozen prefix.json in PANEL.

```sh
export PYTHONPATH=. MUXRT_GRAPH_ARCH=sm_120 MUXRT_CACHE="$WORK/cache"
extensions/graph-cuda/build.sh "$WORK/worker"
python3 -B "$D/projection-plan/providers.py" "$HOST" "$WORK" "$SMOL" "$QWEN" "$D/independent-branches"
python3 -B "$D/stream-weights/bench.py" "$HOST" "$WORK" "$SMOL" "$QWEN" "$WORK/worker"
python3 -B "$D/stream-weights/quality.py" "$HOST" "$WORK" "$SMOL" "$QWEN" "$PANEL" "$D/text-suite" "$WORK/worker"
```
