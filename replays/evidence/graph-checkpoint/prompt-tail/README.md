# State-preserving prompt cuts

MuxRT 1defce65 used the installed 7ae3a710 native host and a rebuilt
CUDA worker on an RTX 5060 Ti. AxonMill 322cadb built paired BF16
deployments from each checkpoint. The control keeps the same worker,
stream configuration, weights and manifest except for removing
`prompt_tail` from the prefix. Both variants already skip intermediate
vocabulary projections and sampling. This comparison isolates the
additional work removed before that projection.

For each checkpoint use the matching builder and worker with the
standalone decoder optimizer.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --prefill-rows 128 --stream-turns 16 --compact-diagnostics \
  --audit-weights --pair-projections --parallel-linear --fuse-residual-rms \
  --fuse-rms-rotary --skip-prompt-logits --output "$PAIR"
```

In a temporary copy of each format directory, remove only
`targets.cuda.worker_options.graph.prefix.prompt_tail` in
`package/muxrt_model.json`. Use the installed measurement interface with
`--decoder --top-scores --repeats 7`, the copy as base and the original
as candidate named `tail`. Screen and holdout use consecutive token IDs
starting at 1 and 1024 respectively for each length. The compressed
reports contain individual timings and ranked score traces.

The ratios below divide the pooled control median by the candidate median
for 128, 257 and 512 input tokens, in order. The 128-token case uses a
single block, so execution should be unchanged.

| Checkpoint | Source | First token | Next 16 tokens |
| --- | --- | --- | --- |
| SmolLM2-135M-Instruct | ONNX | 1.005 / 1.008 / 1.012 | 1.001 / 1.001 / 1.001 |
| SmolLM2-135M-Instruct | Torch Export | 0.977 / 1.018 / 1.014 | 1.000 / 1.000 / 1.000 |
| Qwen3-0.6B | ONNX | 1.003 / 1.017 / 1.019 | 1.000 / 1.000 / 1.000 |
| Qwen3-0.6B | Torch Export | 0.998 / 1.020 / 1.015 | 1.000 / 1.000 / 0.999 |

All 24 comparisons matched generated IDs and the top eight scores at each
of 17 positions. On a separate 257-token binding replay, both intermediate
blocks skipped nodes 471, 472, 474, 478, 479, 480, 481 on SmolLM2 and 495,
496, 498, 502, 503, 504, 505 on Qwen3. No such omissions occurred on the
last block or decode. The native generation check also exercises mixed
batches, rejected cuts through state writes and full diagnostics.

The improvement is small relative to single-block timing variation.
Keep the option explicit. These measurements do not establish parity
against either external reference.
