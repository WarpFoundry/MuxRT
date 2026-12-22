# Direct graph-pair builds

MuxRT df11c904 and AxonMill 1a77166, Linux x86_64, RTX 5060 Ti, CUDA 13.
The test used local trusted BF16 SmolLM2-135M-Instruct and Qwen3-0.6B
checkpoints. The larger ONNX file referenced an external data file.
After initial export, each graph build read only the pair, any external
tensor data and a text asset directory with no checkpoint weights.
A separate checkpoint build audited 272 and 311 parameters respectively.

Both graph orders produced exactly the same model manifest, worker,
weights, plan, deployment, text settings and tokenizer as the audited
build. The logical graph digest matches the plan input. The deployed
graph digest matches the weight audit. The four native bundles reproduced
the same completions per checkpoint for streaming and whole generation.
Mixing SmolLM2 ONNX with Qwen3 PT2 failed the peer identity check and
left no output. The [record](results.json) contains file and source
digests. No external engine or benchmark panel was run for this change.

Use a fresh WORK directory, the installed preview builder as BUILDER,
and the matching AxonMill source checkout and standalone OPTIMIZER.
Use the build environment for both frontends. Allow space for temporary
copies and delete the disposable build directory after comparing results.

```sh
set -e
for s in smol qwen; do
    ck="$SMOL"
    if [ "$s" = qwen ]; then ck="$QWEN"; fi
    mkdir "$WORK/$s-text"
    cp "$ck/config.json" "$ck/tokenizer.json" "$WORK/$s-text/"
    if [ -f "$ck/generation_config.json" ]; then
        cp "$ck/generation_config.json" "$WORK/$s-text/"
    fi
    (cd "$AXON" && python3 -Bm axonmill.compilers.export_decoder "$ck" "$WORK/$s" --capacity 640)
    "$BUILDER" "$OPTIMIZER" "$WORK/$s-text" "$WORK/$s-onnx" \
        --from-graphs "$WORK/$s/decoder.onnx" "$WORK/$s/decoder.pt2"
    "$BUILDER" "$OPTIMIZER" "$WORK/$s-text" "$WORK/$s-pt2" \
        --from-graphs "$WORK/$s/decoder.pt2" "$WORK/$s/decoder.onnx"
    "$BUILDER" "$OPTIMIZER" "$ck" "$WORK/$s-ck"
done
python3 -B replays/evidence/graph-checkpoint/exported-text/check.py "$WORK"
```
