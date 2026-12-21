# Single deployment after dual-source inspection

MuxRT 2dd6adf9, AxonMill 2cdac43, Linux x86_64, RTX 5060 Ti (sm_120).
Use the [checkpoint build environment](../checkpoint-pair/) and the
decoder-only runtime and builder archives. Set HOST and OPTIMIZER to
the installed executables and CHECKPOINT to each trusted local directory.

```bash
set -eu
args=(decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" --capacity 128
      --text --prefill-rows 16 --stream-turns 16)
"$OPTIMIZER" "${args[@]}" --single-deployment --output single
"$OPTIMIZER" "${args[@]}" --keep-exports --output pair
mv pair/exports exports
for format in onnx pt2
do
  for f in package/{worker,weights.bin,muxrt_model.json} deploy.json prefix-plan.json text.json tokenizer.json
  do
    cmp "single/$f" "pair/$format/$f"
  done
done
for deployment in single pair/onnx pair/pt2
do
  "$HOST" generate "$deployment" "The capital of France is" 12
done
```

[Results](results.json) include both receipts and the sum of regular
file sizes in each output directory. Both models used about half the
final space. This excludes temporary exports, build space and runtime
memory. Both paired continuations matched the single deployment.

[Reversing the frontend order](reverse.json) on SmolLM2 with
`--graph exports/decoder.pt2 --peer-graph exports/decoder.onnx` produced
identical packed weights. Supplying SmolLM2 ONNX and Qwen3 Torch together
failed the source check. Flipping one bit in the first byte of a temporary
Qwen3 external weight file failed its ONNX digest check. Neither produced
an output directory. The single deployment checks source identity and
cannot replace independent dual-frontend execution for release qualification.
