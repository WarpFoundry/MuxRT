# Composing decode calibration and graph schedules

2026-12-22, RTX 5060 Ti. AxonMill 91366a5, MuxRT eb0b6506 graph builder
and sm_120 worker, existing decoder-preview-smol host. The pair receipts
record the exact host and optimizer. BF16, single session, capacity 640,
no pruning, speculation or prefix reuse. No release was promoted.

## Internal measurements

For each checkpoint the guarded selection and the fresh selection use
the same two measurement reports. Both use decode-first ranking. The
guard protects the physical plan from [protected-selection](../protected-selection/).
The pair receipts describe the guarded builds. Both kept combined_contiguous.
The fresh selections were replayed separately without the optional guard,
then independently imported into new directories from both exports.
The new plans passed the ordinary selection checks. No guarded deployment
was replaced. The audits, external timings and quality files below refer
to the fresh selections.

SmolLM2 had ten original trials and six calibrated trials. The parent
and five additional trials shared one single-row calibration. Qwen3
had no qualified calibration and timed ten ordinary trials. The fresh
choices were calibrated_terminal_contiguous and terminal_contiguous.
Values in ms pool both panels, both imports and both orders for each
of 16, 128 and 512 prompt tokens. The internal continuation has 16 IDs.

| Workload | Plan | First ID | Next 16 |
|---|---|---|---|
| SmolLM2 | combined_contiguous | 2.220 / 2.540 / 6.887 | 23.037 / 23.439 / 25.320 |
| SmolLM2 | calibrated | 2.245 / 2.532 / 6.887 | 22.097 / 22.490 / 24.385 |
| SmolLM2 | calibrated_terminal_contiguous | 2.193 / 2.505 / 6.768 | 22.114 / 22.511 / 24.389 |
| Qwen3 | combined_contiguous | 4.577 / 7.404 / 18.621 | 59.081 / 59.713 / 63.550 |
| Qwen3 | terminal_contiguous | 4.555 / 7.319 / 18.353 | 59.064 / 59.701 / 63.561 |

Calibration accounts for most of the SmolLM2 continuation gain. The
composition improves median prefill versus calibration alone. Some
short-prompt first-token medians regressed against the protected plan.
Qwen3 had order-specific continuation regressions.

## External comparisons

Fresh performance captures used the ONNX deployment in both launch
orders. Ratios divide peer median latency by MuxRT median latency.
Higher is better. Peak MiB is the maximum across runs, MuxRT first.
Different counts 16-ID trajectories that differed on the 24 timed prompts.

| Workload | Peer | First ID | Next 15 | Peak MiB | Different |
|---|---|---|---|---|---:|
| SmolLM2 | vLLM 0.35.0 | 2.584 / 2.141 / 1.010 | 0.993 / 0.975 / 0.917 | 546 / 672 | 7 |
| SmolLM2 | SGLang 1.0.0 | 2.260 / 1.983 / 1.071 | 0.873 / 0.917 / 0.856 | 546 / 1218 | 9 |
| Qwen3 | vLLM 0.35.0 | 1.632 / 1.067 / 0.916 | 0.941 / 0.934 / 0.912 | 1474 / 1852 | 7 |
| Qwen3 | SGLang 1.0.0 | 1.432 / 0.982 / 0.866 | 0.895 / 0.913 / 0.871 | 1474 / 2358 | 4 |

SmolLM2 first-token medians beat both peers in both orders. All twelve
pooled continuation ratios fall short. Different workers, peer timings
and run conditions prevent attributing changes since earlier external
runs solely to the planner.

For quality, the two new imports agreed on all 384 answers per model
and reproduced the [previous native answers](../live-calibration/).
External answers are from that archive. SmolLM2 scored 44 and lost zero
vLLM-correct and one SGLang-correct answer. Qwen3 scored 86 and lost
two vLLM-correct and one SGLang-correct answer. This is a diagnostic
comparison without a fresh external quality qualification.

## Reproduction

Export both local checkpoints as in [terminal search](../terminal-search/).
Use the corresponding protected graph digest and a trusted CUPTI collector
with this decoder-only optimizer. For each checkpoint run

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
  --peer-graph "$EXPORTS/decoder.pt2" --auto-tune --max-session-mib 128 \
  --calibrate-with "$COLLECTOR" --decode-first --protect-graph "$OLD" --output "$PAIR"
```

Replay the archived selections without a GPU from this directory.

```sh
set -e
for s in smol qwen; do
  old=$(jq -er .artifact.graph_sha256 "../protected-selection/$s.json")
  set -- select-graph-v1 "$s-run-0.json.gz" --repeat "$s-run-1.json.gz" \
    --max-session-mib 128 --min-speedup 1 --require-top-scores --decode-first
  "$OPTIMIZER" "$@" --verify-policy "$s-fresh.json"
  "$OPTIMIZER" "$@" --protect-graph "$old" --verify-policy "$s-protected.json"
done
```

Select .plans[.selected] from each trials file using the fresh policy
name. Import both graphs again through muxrt import --graph with that
plan. Copy the 16-turn deploy.json from each paired deployment. Verify
worker, weights and manifest digests against the fresh policy artifact.
Run audit-decoder-v1 with both imports. Use replays.benchmarks.graph_baseline
with HOST, ONNX directory, checkpoint, audit, --capacity 640 and --reference
vllm or sglang. Add --capture-lengths only for vLLM. Follow
[quality.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/quality.py) with the live-calibration archive
and the two fresh deployment directories per checkpoint.
