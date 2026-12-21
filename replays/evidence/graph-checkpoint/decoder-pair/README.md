# Paired autoregressive deployments

AxonMill b77d08f built a standalone optimizer. MuxRT used the native
release host, CUDA probe and sm_120 worker from 7bd6c54a. The runtime
check isolates the native executables on PATH. These are local import and
execution checks on an RTX 5060 Ti. They do not repeat the external timing
or quality panels.

Rebuild the tool from that AxonMill revision and validate either saved
report without a CUDA device or the model files.

```sh
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.build_optimizer "$OPTIMIZER")
for report in checkpoint.json sdpa.json
do
  "$OPTIMIZER" verify-decoder-v1 "$report" --require-pair --require-prefix-replay
done
```

## ONNX first

Use the Qwen3-0.6B BF16 checkpoint and its static 640-row exports. From
the MuxRT root run these commands with fresh output directories.

```sh
python3 "$AXONMILL/axonmill/compilers/export_decoder.py" "$MODEL" "$EXPORTS" --capacity 640
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
  --peer-graph "$EXPORTS/decoder.pt2" --output "$PAIR" --prefill-rows 512 \
  --pair-projections --fuse-rms-rotary --parallel-linear --fuse-residual-rms --max-session-mib 512
for fmt in onnx pt2
do
  python3 -I "$AXONMILL/axonmill/compilers/check_weights.py" "$MODEL" "$PAIR/$fmt" > "$EXPORTS/$fmt-audit.json"
  cmp "$EXPORTS/$fmt-audit.json" replays/evidence/graph-checkpoint/deployed-stream/audit.json
done
python3 -m replays.benchmarks.graph_release "$HOST" "$OPTIMIZER" \
  "$EXPORTS/decoder.onnx" "$EXPORTS/decoder.pt2" --pair "$PAIR" \
  --prompt $(seq 1 17) --count 17 > checkpoint.json
```

Both 311-parameter audits matched. [Native replay](checkpoint.json)
compares repeated generation, prompt continuation, decode continuation
and 16 requests with fresh prefixes per frontend.

## Torch first

Use a separate output path for this [SDPA replay](sdpa.json). The test
covers 32 fresh prefixes per frontend. The [concurrent test](sessions.json)
checks slot cancellation, replacement and continuation at width two.

```sh
python3 - <<'PY'
from builders.graph.check_sdpa import Block
import torch
torch.manual_seed(13)
model = Block().eval().bfloat16()
torch.export.save(torch.export.export(model, (torch.arange(48),)), "same.pt2")
with torch.no_grad():
    model.key.weight[0, 1] += 1
torch.export.save(torch.export.export(model, (torch.arange(48),)), "other.pt2")
PY
python3 -B "$AXONMILL/axonmill/compilers/standard_onnx.py" same.pt2 same.onnx --external-data
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph same.pt2 --peer-graph same.onnx \
  --output "$SMALL" --prefill-rows 48 --batch-size 2 --max-sessions 3 --pack-scratch --fit-history
python3 -m replays.benchmarks.graph_sessions "$HOST" "$SMALL/onnx" "$SMALL/pt2" > sessions.json
python3 -m replays.benchmarks.graph_release "$HOST" "$OPTIMIZER" same.onnx same.pt2 \
  --pair "$SMALL" --count 33 > sdpa.json
```

Using other.pt2 in place of same.pt2 with a fresh output path failed the
weight digest check. The failed pair left no output directory. A pair
records one shared planning decision. The existing independent planning
checks remain available without the pair flag.
