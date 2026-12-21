# Compare linear execution providers on two complete BF16 graphs

AxonMill 8b8dcaf and the CUDA 13 graph worker from this change, RTX 5060 Ti.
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
  --linear-provider cublas --measure-plans screen.json holdout.json --output "$PAIR"
```

Both frontends run the 16/64/96-token screening and holdout panels with
seven samples after warmup. Recompute each decision with D set to smol
or qwen. Every alternative increased observed memory. The default plan
stayed selected for both checkpoints.

```bash
"$OPTIMIZER" select-graph-v1 "$D/run-0.json.gz" --repeat "$D/run-1.json.gz" \
  --max-session-mib 512 --min-speedup 1 --verify-policy "$D/policy.json"
```

## Separate stream timing

Each stream.json.gz contains native runs using graph_baseline.panel with
seed 2901 and graph_baseline.run at capacity 640 with the published stream
settings. Replay the same 30 prompts, discard six warmups, and generate 16
tokens per request. Run the following four configurations in order then
repeat in reverse order. The manifest hashes identify the measured plans.

| Run | Plan | Scope |
| --- | --- | --- |
| plain | original | Native |
| head | cublas_terminal | Only weights used exclusively in the terminal suffix |
| body | cublas_body | Other independent weights |
| mixed | cublas | Both groups |

Ratios divide pooled native medians by mixed medians. Output changes
count disagreements on the 24 measured greedy sequences. Repeated runs
of the same configuration reproduced the sequences.

| Model | First token 16 / 128 / 512 | Decode 16 / 128 / 512 | Changed | Native / mixed peak MiB |
| --- | --- | --- | ---: | --- |
| SmolLM2 | 1.041 / 1.043 / 1.179 | 0.748 / 0.748 / 0.770 | 4 | 578 / 590 |
| Qwen3 | 1.125 / 1.235 / 1.088 | 0.973 / 0.974 / 0.976 | 6 | 1634 / 1646 |

Keep the native default. These internal comparisons do not establish
external parity or task accuracy.
