# Measured prefill block choices

AxonMill 81dd1a1, MuxRT a5d33621, one RTX 5060 Ti. Each checkpoint used
a local BF16 export with capacity 640, greedy feedback, one session and
no speculation, pruning or prefix reuse. The default planner evaluated
eight plans across ONNX and Torch Export. It repeated the screen and
holdout in both launch orders with seven samples per length and order.
Each prompt generated one ID followed by 16 more. The reports include
the top eight scores for the predictions. These are internal calibration
prompts. [External release checks](../forward-suite/) remain separate.

Use matching decoder-only builds of the optimizer, host and builder.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --auto-tune --max-session-mib 128 --audit-weights --output "$PAIR"
```

Replay the archived decisions from this directory without a GPU.

```sh
for model in smol qwen; do
  "$OPTIMIZER" select-graph-v1 "$model-run-0.json.gz" \
    --repeat "$model-run-1.json.gz" --max-session-mib 128 \
    --min-speedup 1 --require-top-scores --verify-policy "$model-policy.json"
done
```

Run 0 measures ONNX and run 1 measures PT2. The trials files contain the
plans, workspace sizing and calibration prompts. Compare `combined` with
`blocked`, or their `_contiguous` counterparts. The latter of each pair
uses 256 rows and skips work after the last required history write on
intermediate prompt blocks. The 512-row alternatives remain eligible.

## Outcome

Both choices remained `combined_contiguous`. Ratios are the minimum of
the seed median latency divided by the tested plan median latency across
holdout lengths 16, 128 and 512, both orders and both imports. Workspace
is the session reservation in MiB. The smaller alternative failed the
first-token check even though it reserved less memory.

| Checkpoint | Plan | First | Next 16 | Session MiB |
|---|---|---:|---:|---:|
| SmolLM2-135M-Instruct | combined_contiguous | 1.032 | 1.089 | 18 |
| | blocked_contiguous | 0.949 | 1.090 | 16 |
| Qwen3-0.6B | combined_contiguous | 1.061 | 1.054 | 79 |
| | blocked_contiguous | 0.830 | 1.053 | 75 |

## Separate offline inspection replay

For each checkpoint, retain the eight ONNX trial folders in launch order
before temporary cleanup. Use their deploy.json, manifest and worker with
one hard-linked copy of the audited weights. Call
`builders.graph.measure.decoder_plans(folders, 512)` from a5d33621 then
d19a30cb, counting bytes passed to hashlib.file_digest for weights.bin.
Require the complete return value to equal the run-0 artifacts in both cases.
Each comparison below is one wall-clock sample with local filesystem caching.
Only the number of weight reads is deterministic.

| Checkpoint | Reads before / after | Bytes before / after | Seconds before / after |
|---|---:|---:|---:|
| SmolLM2-135M-Instruct | 22 / 1 | 5922264832 / 269193856 | 1.774 / 0.172 |
| Qwen3-0.6B | 22 / 1 | 26233405440 / 1192427520 | 7.089 / 0.415 |

Each measurement still inspects the packages independently before and
after execution. The inspection change affects offline work only.
