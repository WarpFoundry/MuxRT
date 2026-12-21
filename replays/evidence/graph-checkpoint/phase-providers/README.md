# Compare phase-specific execution on two complete BF16 graphs

AxonMill a9bf0e1 and the CUDA 13 graph worker from this change, RTX 5060 Ti.
The same worker serves every candidate. Both distributions keep their
original paired fusions. Independent matrix weights may retain native
packing or use their canonical BF16 rows through cuBLAS with FP32 compute,
reduced precision reductions disabled and zero caller workspace.

## Build and selection

Use the installed decoder runtime, builder, and standalone optimizer.
Set CHECKPOINT to SmolLM2-135M-Instruct or Qwen3-0.6B and add
`--fuse-rms-rotary` for Qwen3. Run in this directory with absolute paths.

```bash
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --prefill-rows 512 --stream-turns 16 --max-session-mib 512 \
  --pair-projections --parallel-linear --fuse-residual-rms --audit-weights \
  --linear-provider cublas-prefill --measure-plans screen.json holdout.json --output "$PAIR"
```

Both frontends run the 16/128/512-token screening and holdout panels with
seven samples after warmup. Recompute each decision with D set to smol
or qwen. Every alternative increased observed memory. The default plan
stayed selected for both checkpoints.

```bash
"$OPTIMIZER" select-graph-v1 "$D/run-0.json.gz" --repeat "$D/run-1.json.gz" \
  --max-session-mib 512 --min-speedup 1 --verify-policy "$D/policy.json"
```

## Separate stream comparison

For a fixed pair omit `--measure-plans screen.json holdout.json` and use
a fresh output directory. Run `python3 check_phases.py "$HOST" "$PAIR"`
to compare Torch Export and ONNX execution with 1 and 17 input tokens.
This checks the actual provider per phase, including a one-row prompt.

Each stream.json.gz records four ONNX plans with identical weights and
worker. Use the fixed plan as prefill, remove linear_providers for native,
swap the phase values for decode, or replace each binding with the string
`cublas` for both. The stream panel uses graph_baseline.panel with seed
2901, capacity 640, 24 timed prompts across lengths 16, 128 and 512,
and 16 generated tokens. Repeat the four plans in reverse order.
Compare pooled medians at length 512 in milliseconds. Changed sequences
count distinct panel positions across all lengths against native in the
first pass. The reverse pass reproduced the same IDs for each plan.

| Model | cuBLAS phase | First token | Remaining 15 | Changed / 24 |
| --- | --- | ---: | ---: | ---: |
| SmolLM2 | none | 6.93 | 25.37 | 0 |
| SmolLM2 | prefill | 5.87 | 33.93 | 0 |
| SmolLM2 | decode | 7.85 | 32.88 | 4 |
| SmolLM2 | both | 5.87 | 32.85 | 4 |
| Qwen3 | none | 18.69 | 60.06 | 0 |
| Qwen3 | prefill | 17.18 | 84.33 | 0 |
| Qwen3 | decode | 21.66 | 61.50 | 6 |
| Qwen3 | both | 17.18 | 61.49 | 6 |

Using canonical rows in both phases avoids a second weight copy. It also
changes the native decode path. All three alternatives added 12 MiB to
observed peak memory. These comparisons cover internal plan selection
only. External accuracy and performance qualification remain open.
