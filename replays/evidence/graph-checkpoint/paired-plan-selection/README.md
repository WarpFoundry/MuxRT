# Compare physical plans at a fixed deployment policy

AxonMill 3b65cec, MuxRT decoder archives built from this change, one
RTX 5060 Ti. Each plan uses inherited CPU placement and 16 stream turns.
Both imports run in both orders on two disjoint panels. Each cell uses
seven samples after warmup. The figures below are the minimum control
median divided by candidate median over lengths, orders and imports.
The first response returns one ID. A continuation returns 16 more.

| BF16 checkpoint | Alternative | Holdout first | Holdout decode | Selected |
| --- | --- | ---: | ---: | --- |
| SmolLM2-135M-Instruct | combined | 1.054 | 1.079 | combined |
| Qwen3-0.6B | contiguous | 0.979 | 1.004 | original |

The first control used the default graph at a 96-row prefill limit.
The second used the preconfigured [external comparison plan](../native-probe-bf16/).
Two proposals duplicated that plan. Contiguous history lost first-token
performance so the original survived. Its manifest and parameter audit
match the previous external comparison. The 17-step [prefix check](Qwen3-0.6B/probe.json)
also passed. Neither result demonstrates parity with a reference engine.
Both chosen policies passed installed selection on each final package,
and both text commands produced identical continuations within each pair.

Run in Bash with absolute paths to a new output, the checkpoint directory,
the installed host and the standalone optimizer. For SmolLM2 use CAP=128,
ROWS=96 and no extra options. For Qwen3 use CAP=640, ROWS=512 and the
extra options shown below.

```bash
extra=()
if [ "$CAP" = 640 ]; then
  extra=(--pair-projections --fuse-rms-rotary --parallel-linear --fuse-residual-rms --keep-exports)
fi
python3 - "$CAP" <<'PY'
import json, sys
from pathlib import Path
lengths = (16, 64, 96) if int(sys.argv[1]) == 128 else (16, 128, 512)
for start, name in enumerate(("screen", "holdout"), 1):
    Path(name+".json").write_text(json.dumps([dict(token_ids=list(range(start, start+n))) for n in lengths]))
PY
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity "$CAP" --prefill-rows "$ROWS" --stream-turns 16 --max-session-mib 512 \
  --audit-weights --text --measure-plans screen.json holdout.json \
  --output "$PAIR" "${extra[@]}"
```

To replay either archived decision offline, set D to that checkpoint's
evidence directory and run

```bash
"$OPTIMIZER" select-graph-v1 "$D/run-0.json.gz" --repeat "$D/run-1.json.gz" \
  --max-session-mib 512 --min-speedup 1 --verify-policy "$D/policy.json"
```
