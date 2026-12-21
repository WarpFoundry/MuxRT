# Resuming an unaligned prompt

One RTX 5060 Ti, BF16, one active session per process, no prefix reuse
between requests. AxonMill 3d64819 and the local MuxRT graph builder for
sm_120. Two resident workers use the same host, worker binary, manifest
except for the new limit, weights, reservation and direct stream settings.
Both use contiguous history. Each frontend was imported independently.

The first chunk is accepted before timing starts. The client times
submission of the remaining IDs through the first generated ID.
Three warmup pairs and 24 measured pairs alternate launch order.
Ratios are control median time divided by candidate median time.
The timed runs generate one ID. Separate traced and untraced checks
generate 16 IDs and verify equal continuations. The four reports retain
those IDs, block lengths, artifact identities and raw times.

| Initial + remaining tokens | Original prefill blocks | With limit 128 | SmolLM2 ONNX / Torch | Qwen3 ONNX / Torch |
| --- | --- | --- | --- | --- |
| 11 + 21 | 11, 5, 16 | 11, 21 | 1.798 / 1.911 | 1.865 / 1.867 |
| 16 + 112 | 16, 112 | unchanged | 0.979 / 0.994 | 0.996 / 0.993 |
| 17 + 111 | 17, 15, 96 | 17, 111 | 1.427 / 1.441 | 1.287 / 1.275 |
| 31 + 481 | 31, 1, 480 | unchanged | 0.997 / 1.007 | 0.998 / 1.008 |

The choice of 128 is experimental. An exploratory unrestricted build
merged the 481 remaining rows and took substantially longer. This
measurement covers the final prompt chunk only. It cannot establish
single-message prefill performance, decode throughput or external parity.

## Reproduce

Use the [paired exports](../joint-history/) at capacity 640 for
SmolLM2-135M-Instruct or Qwen3-0.6B. From the AxonMill checkout,
with an absolute path for WORK and the installed MuxRT host, run

```sh
python3 -m axonmill decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
  --peer-graph "$EXPORTS/decoder.pt2" --prefill-rows 512 --stream-turns 16 \
  --pair-projections --parallel-linear --fuse-residual-rms --fuse-rms-rotary \
  --coalesce-rows 128 --output "$WORK/pair"
```

From the MuxRT checkout, remove only the experimental limit to build
the control. Use the direct profile from the measured deployment.

```sh
python3 - "$WORK" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
plan = json.loads((root/"pair/onnx/prefix-plan.json").read_bytes())
assert plan.pop("coalesce_rows") == 128 and plan["contiguous_history"]
(root/"control.json").write_text(json.dumps(plan))
PY
for fmt in onnx pt2; do
  base="$WORK/base-$fmt"
  "$HOST" import --graph "$EXPORTS/decoder.$fmt" "$base" --plan "$WORK/control.json"
  cp "$WORK/pair/$fmt/deploy.json" "$base/deploy.json"
  python3 -Bm replays.benchmarks.graph_prompt_resume "$HOST" "$base" "$WORK/pair/$fmt"
done
```
