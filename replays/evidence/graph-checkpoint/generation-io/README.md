# Native generation result transfers

Control e203cebe, candidate 74b71831, AxonMill f263599, RTX 5060 Ti,
sm_120. The worker can validate the last narrowed prefill prediction
without downloading unused prompt slots. Full projection mode still
checks every prediction. Direct commands may defer validation to the
command fence. Contiguous history allows one copy for a generated range
even when it spans multiple logical pages.

## Results

Both [first run](paired.json.gz) and [repeat](verified.json.gz) use the
[deployed BF16 plan](../deployed-stream/README.md) on Qwen3-0.6B. Each
run orders the workers as ONNX control, ONNX candidate, Torch candidate,
Torch control. Each process warms up on six requests before 24 measured
requests. All generated IDs matched the frozen native history in each
process. Peak sampled memory stayed at 1634 MiB.

Ratios divide control median time by candidate median time. First is the
client's first token. Decode covers the next 15 tokens.

| Prompt length | First run first | First run decode | Repeat first | Repeat decode |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1.0218 | 1.0043 | 0.9973 | 1.0050 |
| 128 | 1.0086 | 1.0030 | 1.0052 | 1.0045 |
| 512 | 1.0049 | 1.0021 | 0.9975 | 0.9976 |

The repeated measurements do not establish a consistent latency gain.
They compare two MuxRT builds only. The first run saved the full report
before an incorrect console summary lookup failed. Values above use the
saved medians. The repeat includes a separate untimed CUPTI probe.

For a first-token-only request, synchronous device-to-host copies for
16, 128 and 512 input tokens fell from [64, 4], [512, 4] and [2048, 4]
bytes to [4] bytes each on both imports. With a single 16-output request,
the candidate still transfers [4, 4, 60] bytes on the paged plan. The
[contiguous control](direct-copies.json) changes only the plan's
contiguous_history field and records [4, 64] on the candidate.
The probe counts synchronous cudaMemcpy calls, not all CUDA activity.

[Boundary tests](fence.json.gz) include 24 prompt and continuation
checks, 14 invalid prompt cases, 20 invalid generation cases and four
shared or routed requests. The small synthetic timings are separate
from the checkpoint results.

## Reproduce

Use the deployed plan procedure to build onnx and pt2 folders under
WORK with the control worker. Build NEW from the candidate worker with
the same flags. Use absolute paths. From MuxRT in Bash, with the CUDA
13 include and library paths available, run the following.

```bash
d=replays/evidence/graph-checkpoint/deployed-stream
for f in onnx pt2; do
  cp -r "$WORK/$f" "$WORK/$f-new"
  cp "$NEW" "$WORK/$f-new/package/worker"
done
g++ -std=c++17 -O2 -shared -fPIC replays/benchmarks/native_stock/graph_copies.cpp \
  -Wl,-l:libcupti.so.13 -o "$WORK/copies.so"
python3 -m replays.benchmarks.graph_generation_io "$HOST" "$WORK" "$CHECKPOINT" \
  "$d/audit.json" "$d/vllm-perf.json.gz" "$WORK/copies.so" > "$WORK/repeat.json"
python3 -m builders.graph.check_stream_window "$HOST" "$NEW" "$WORK/onnx/package/worker" \
  "$AXONMILL/axonmill/compilers/prefix.py" > "$WORK/fence.json"
```

For the contiguous probe, import the same base with contiguous_history
set to true in the plan, copy deploy.json from the original measurement
and call graph_generation_io.copies with the first three frozen histories
for each worker. Keep this probe separate from the paired timing panel
because the graph digest changes.
