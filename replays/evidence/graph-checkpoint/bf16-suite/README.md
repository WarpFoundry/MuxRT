# Two BF16 graph topologies on one runtime

The runtime and graph builder are the same archived binaries for both
models. MuxRT d32e59dc, AxonMill 0dd2cba, RTX 5060 Ti. The original
checkpoints are Qwen3-0.6B and SmolLM2-135M-Instruct. Use the versions,
driver, device and deployment digests recorded in the raw reports.

## Recompute without a GPU

Run from MuxRT with the standalone AxonMill suite checker. Exit code 1
means a valid capture failed qualification. Exit code 2 means invalid input.

```sh
D="$PWD/replays/evidence/graph-checkpoint/bf16-suite"
LABELS="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
"$OPTIMIZER" check-decoder-suite-v1 \
  --workload qwen "$LABELS" "$D/qwen" \
  --workload smol "$D/smol/labels.json.gz" "$D/smol"
```

The suite checks both reference engines for each graph. It reports common
failures separately from the full results. A failure on any individual
workload still prevents promotion.

## Reproduce

Use the [dual-reference protocol](../dual-reference/) with one active
request and 640 context tokens. All engines use the original unpruned
BF16 checkpoint and greedy decoding with speculation and prefix reuse
disabled. Time first delivery and the next 15 IDs on the ONNX deployment.
Run each question on both native imports and the external engine, in
both orders. Use a fresh temporary directory WORK for each checkpoint.

```bash
set -eu
P="$WORK/pair"
extra=()
converted=()
PANEL="$ORIGINAL_PANEL"
if [ "$MODEL" = smol ]; then
  python3 -m replays.benchmarks.graph_panel "$ORIGINAL_PANEL" "$QWEN" "$CHECKPOINT" "$WORK/converted"
  PANEL="$WORK/converted/panel.json"
  converted=(--converted-labels "$WORK/converted/labels.json.gz")
else
  extra=(--fuse-rms-rotary)
fi
"$BUILDER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" --capacity 640 \
  --stream-turns 16 --prefill-rows 512 --pair-projections --parallel-linear \
  --fuse-residual-rms "${extra[@]}" --max-session-mib 512 --audit-weights --keep-exports --output "$P"
```

In the environment for each ENGINE (vllm and sglang) run the following.

```bash
flags=()
if [ "$ENGINE" = vllm ]; then flags=(--capture-lengths); fi
python3 -m replays.benchmarks.graph_baseline "$HOST" "$P/onnx" "$CHECKPOINT" \
  "$P/weight-audit.json" --capacity 640 --reference "$ENGINE" "${flags[@]}" >"$WORK/$ENGINE-perf.json"
python3 -m replays.benchmarks.graph_quality "$HOST" "$CHECKPOINT" "$PANEL" \
  "$P/onnx" "$P/weight-audit.json" "$P/pt2" "$P/weight-audit.json" "${converted[@]}" \
  --frontends "$P/exports/decoder.onnx" "$P/exports/decoder.pt2" --reference "$ENGINE" \
  >"$WORK/$ENGINE-answers.json"
gzip -n "$WORK/$ENGINE-perf.json" "$WORK/$ENGINE-answers.json"
```

The SmolLM2 timing deployment and the separately retained export build
had byte-identical audits, manifests, workers, weights and deploy.json.
The original 384 question IDs, order, labels and options are fixed for
both checkpoints. Qwen3 keeps the original chat format. SmolLM2 uses a
plain completion ending in `The correct answer is (`. A first conversion
with a redundant instruction reached 637 tokens and SGLang rejected it
at its 633-token input limit. The final conversion removes that instruction
uniformly, giving a maximum of 629. No questions or options were dropped.
Only compare scores within each checkpoint. Do not use this small subset
to infer general model quality.

## Results and phase diagnostics

AxonMill aa72d8c recomputed the [decision](decision.json.gz). The following
ratios use pooled medians. The decision checks both orders individually.

| Checkpoint | Peer | Correct native / peer | First token 16 / 128 / 512 | Decode 16 / 128 / 512 |
| --- | --- | --- | --- | --- |
| Qwen3 | vLLM | 86 / 87 | 1.674 / 1.123 / 0.912 | 0.936 / 0.927 / 0.908 |
| Qwen3 | SGLang | 86 / 87 | 1.384 / 0.978 / 0.850 | 0.889 / 0.906 / 0.864 |
| SmolLM2 | vLLM | 44 / 43 | 2.539 / 2.174 / 0.939 | 0.926 / 0.907 / 0.832 |
| SmolLM2 | SGLang | 44 / 44 | 2.461 / 2.158 / 1.082 | 0.813 / 0.853 / 0.775 |

Use AxonMill 74ddb7e and its CUDA 13 graph_activity.cpp collector to
reproduce the independent GPU profiles. Build the collector in a temporary
directory and run from AxonMill with the CUDA include and library paths set.

```bash
g++ -O2 -shared -fPIC -std=c++17 axonmill/compilers/graph_activity.cpp \
  -o "$WORK/activity.so" -l:libcupti.so.13
for n in 16 128 512; do
  python3 -Bm axonmill.compilers.graph_profile "$HOST" "$P/onnx" "$WORK/activity.so" \
    --prompt-tokens "$n" --decode-steps 15 >"$WORK/profile-$n.json"
done
```

Each profile uses consecutive IDs, one warmup, four measured requests and the
published 16-turn stream. One 16-token SmolLM2 capture contained overlapping
intervals and was rejected and repeated. All six accepted profiles match
the timed plan, worker, weights, graph, host and stream configuration.
The sum of decode kernel durations divided by the decode span was
97.62–97.92% for Qwen3 and 94.52–95.10% for SmolLM2. Inter-step gaps
occupied under 0.02% of the span. These instrumented spans exclude client
handoff. They do not measure GPU occupancy or establish the cause of the
difference from either peer.
