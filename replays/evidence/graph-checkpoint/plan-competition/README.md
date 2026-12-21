# Measuring cross-node plans on RTX 5060 Ti

AxonMill 99f23c8 proposed two alternatives to the original greedy plan.
The paired plan groups eligible projections and combines RMS with rotary
operations. The combined plan also enables parallel linear operations and
residual RMS fusion. Both exports used the same checkpoint for each model.

## Internal selection at capacity 160

Each cell gives the minimum ratio of original to combined median time
across 16, 64 and 128 input tokens, Torch and ONNX, and both launch orders.
Each timing uses seven repeats. Decode covers the next 16 tokens after
resuming. These are comparisons within MuxRT.

| Checkpoint | Screen first | Screen decode | Holdout first | Holdout decode |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 1.054 | 1.056 | 1.066 | 1.071 |
| Qwen3-0.6B | 1.051 | 1.039 | 1.048 | 1.029 |

Both selected combined. Paired had the smallest workspace on each model
but failed the latency criteria. Workspace excludes weights and other
device allocations. The short synthetic prompts check plan selection and
output preservation. They cannot establish task accuracy.

From the MuxRT root set AXONMILL to the optimizer checkout, HOST to the
installed muxrt binary, SOURCE to the checkpoint and MODEL to an unused
output directory. Run once per checkpoint.

```sh
D="$PWD/replays/evidence/graph-checkpoint/plan-competition"
python3 -B "$AXONMILL/axonmill/compilers/export_decoder.py" "$SOURCE" "$MODEL" --capacity 160
PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.compete_plans \
  --muxrt "$HOST" --source "$MODEL/decoder.onnx" --source "$MODEL/decoder.pt2" \
  --proposer axonmill.compilers.compete_plans:cross_node \
  --measure replays.benchmarks.graph_variants:compare --max-session-mib 128 \
  --repeats 7 --screen "$D/screen.json" --holdout "$D/holdout.json" --output "$MODEL/final"
```

## External qualification at capacity 640

Rebuild Qwen3-0.6B independently using the [dual-reference procedure](../dual-reference/README.md).
Add `--parallel-linear --fuse-residual-rms` to the 512-row plan and
`--turns 16` to both performance and quality commands for each engine.
This tests transfer of the transform choices to a larger context.

The external trial label `paired` denotes the two-reference evaluation
of the combined plan. The following ratios aggregate launch orders.
Qualification also checks each order separately.

| Reference | Input tokens | First | Decode |
| --- | ---: | ---: | ---: |
| vLLM | 16 | 1.789 | 0.927 |
| vLLM | 128 | 1.102 | 0.924 |
| vLLM | 512 | 0.922 | 0.899 |
| SGLang | 16 | 1.443 | 0.885 |
| SGLang | 128 | 1.002 | 0.903 |
| SGLang | 512 | 0.867 | 0.861 |

Both imports scored 86/384 against 87/384 for each reference.
Peak memory was 1634 MiB for MuxRT, 1762 for vLLM and 2358 for SGLang.
The worst individual order gave ratios of 0.854 first and 0.860 decode.
Promotion was rejected and no release directory was created.

## Offline replay

Use an empty absolute WORK directory and an absolute AXONMILL path.
From the MuxRT root run the following with Bash.

```bash
set -e
D="$PWD/replays/evidence/graph-checkpoint/plan-competition"
for model in SmolLM2-135M-Instruct Qwen3-0.6B; do
  for n in 0 1; do
    gzip -dc "$D/$model/run-$n.json.gz" > "$WORK/run-$n.json"
  done
  PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.select_regions \
    "$WORK/run-0.json" --repeat "$WORK/run-1.json" --max-session-mib 128 > "$WORK/replay"
  cmp "$WORK/replay" "$D/$model/policy.json"
done
D="$PWD/replays/evidence/graph-checkpoint/plan-competition"
LABELS="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
for f in "$D"/*.json.gz; do gzip -dc "$f" > "$WORK/$(basename "$f" .gz)"; done
(
  cd "$AXONMILL"
  python3 -Bm axonmill.compilers.qualify_decoder "$LABELS" \
    "$WORK/vllm-answers.json" "$WORK/vllm-perf.json" \
    --second "$WORK/sglang-answers.json" "$WORK/sglang-perf.json" > "$WORK/decision.json"
  python3 -Bm axonmill.compilers.build_optimizer "$WORK/optimizer"
)
cmp "$WORK/decision.json" "$D/decision.json"
status=0
"$WORK/optimizer" promote-decoder-v2 --labels "$LABELS" --candidate paired \
  "$WORK/vllm-answers.json" "$WORK/vllm-perf.json" \
  "$WORK/sglang-answers.json" "$WORK/sglang-perf.json" > "$WORK/promotion.json" || status=$?
test "$status" = 1
cmp "$WORK/promotion.json" "$D/promotion.json"
```
