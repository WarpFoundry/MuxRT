# Isolated MXFP8 Tensor Core replay

This SM120a experiment is external to the release worker. It uses the
native 16 by 8 by 32 block-scaled instruction. It reads E4M3 bytes and
per-32 E8M0 scales from the existing row-major allocations. It does
not requantize, transpose or write the checkpoint. The original activation
rounding formula is retained. The worker now keeps those activation
codes and scales packed in the existing scratch buffer. Four warps
partition the reduction and combine partial sums in FP32. The changed
summation order can change the selected tokens.

The native grid covers aligned groups with output widths divisible by
16, input widths divisible by 32 and one to eight inputs. Unsupported
groups keep the old implementation. The experiment covers both decode
and prefill. It leaves the router, NVFP4 experts, BF16 projections,
recurrent state and E4M3 KV cache unchanged.

## Run against an isolated installation

Use a CUDA toolkit that supports compute_120a, an SM120 GPU and the
ordinary mixed-worker build dependencies. The script requires GNU patch,
strip and jq. It patches a temporary source copy and refuses to overwrite
an existing plugin. Before building the worker it checks exact
representable products, row masks and scales for 1, 4 and 8 warps.

```bash
export MUXRT_MODEL_PLUGINS="$WORK/plugins" MUXRT_LOCAL_STORAGE=reference
export MUXRT_CACHE="$WORK/cache"
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
panel=replays/benchmarks/decoder_panel
bash "$e/verify-input.sh" "$MODEL"
bash "$panel/mx-tile/build.sh" "$MUXRT_MODEL_PLUGINS"
"$HOST" import "$MODEL" "$WORK/mx" --context-tokens 2048 --max-sessions 1
"$CLIENT" probe-muxrt 5 "$HOST" "$WORK/mx" >"$WORK/mx-5.jsonl"
bash "$panel/check-resume.sh" "$HOST" "$WORK/mx" --scores
bash "$e/verify-input.sh" "$MODEL"
```

Use the [speed client](../q4-speed/) and run the [question panels](../questions/)
with that same worker. Record the binary digest, toolchain and input
hashes. Avoid drawing performance conclusions from the small arithmetic
check. See the [mixed-worker replay](../../../evidence/graph-checkpoint/qwen4-fp4-local/mx-tile/)
for the measured scope.
