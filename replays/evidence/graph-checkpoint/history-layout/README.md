# Decoder history storage on RTX 5060 Ti

AxonMill 34c240f compares incremental greedy plans with identical weights,
worker, arithmetic, state ownership, prompt blocks and session budgets.
The default grows history on demand. The direct candidate takes a single
allocation per full history on first use and indexes it by row. This
avoids mapping later pages at the cost of earlier allocation. The worker
still reserves the same worst-case capacity. Windowed histories retain
their original policy.

The experiment uses the [same panels](../plan-competition/README.md)
and two independent imports per checkpoint. Each report measures both
launch orders with seven repeats per case. Ratios are original median
time divided by candidate median time. Reported minima span launch orders,
frontends and prompt lengths of 16, 64 and 128. Decode measures 16 tokens
after resume. These are internal comparisons at capacity 160. They do
not measure external engine parity or task accuracy.

| Checkpoint | Workspace bytes, either | Screen first | Screen decode | Holdout first | Holdout decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 17225472 | 0.948 | 0.993 | 0.951 | 0.989 |
| Qwen3-0.6B | 59626240 | 0.992 | 0.996 | 0.981 | 0.998 |

For each checkpoint the recorded outputs match across both layouts,
frontends and launch orders for each panel. The median decode ratio
over the 24 comparisons per checkpoint (two panels, two frontends, two
orders and three lengths) was 1.018 and 1.008 respectively. Some cases
slowed down. Both policies retained the original paged layout.
Timing differences this small may reflect measurement variability.

## Reproduction

From the MuxRT checkout set AXONMILL to the optimizer root, HOST to a
host with the matching builder and CUDA probe, SOURCE to the local
checkpoint and MODEL to an unused export directory. Repeat per checkpoint.

```sh
R="$PWD/replays/evidence/graph-checkpoint/plan-competition"
python3 -B "$AXONMILL/axonmill/compilers/export_decoder.py" "$SOURCE" "$MODEL" --capacity 160
PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.compete_plans \
  --muxrt "$HOST" --source "$MODEL/decoder.onnx" --source "$MODEL/decoder.pt2" \
  --pipeline direct axonmill.compilers.compete_plans:contiguous_history \
  --measure replays.benchmarks.graph_variants:compare --max-session-mib 128 \
  --repeats 7 --screen "$R/screen.json" --holdout "$R/holdout.json" --output "$MODEL/final"
```

## Standalone replay

Set WORK to an empty absolute directory and AXONMILL to the absolute checkout path.

```sh
set -e
D="$PWD/replays/evidence/graph-checkpoint/history-layout"
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.build_optimizer "$WORK/optimizer")
for m in SmolLM2-135M-Instruct Qwen3-0.6B; do
  "$WORK/optimizer" select-graph-v1 "$D/$m/run-0.json.gz" --repeat "$D/$m/run-1.json.gz" \
    --max-session-mib 128 --verify-policy "$D/$m/policy.json" > "$WORK/$m.json"
done
```
