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

## One graph per deployment

With AxonMill 856277a and the same host and worker, each format on its
own reproduced all seven file hashes above, the logical graph and weights
digests, and both forms of generation on each checkpoint. The optimizer
SHA256 was 2d499c306719b9af3672c41e55a6e8152ee4c49f2593c56f3483545d4db0353c.
The preview receipt explicitly identifies one source. No cross-format
check or independent weight audit occurs in the single build.

Reuse the export and text asset steps above in a new WORK directory,
using the full model names below for s. Replace the bundle steps with

```sh
for s in SmolLM2-135M-Instruct Qwen3-0.6B; do
    for fmt in onnx pt2; do
        "$BUILDER" "$OPTIMIZER" "$WORK/$s-text" "$WORK/$s-$fmt" \
            --from-graph "$WORK/$s/decoder.$fmt"
    done
done
python3 -B replays/evidence/graph-checkpoint/exported-text/check_single.py "$WORK"
```
