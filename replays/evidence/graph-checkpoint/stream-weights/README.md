# Streaming weight reads on the BF16 graph worker

Rejected for the default engine. On a single RTX 5060 Ti (CUDA 13,
sm_120), the optional experiment gives packed weight reads a streaming
cache hint when only one group of rows uses the matrix. The graph,
weights, reduction order and capture schedule are unchanged. The control
rebuild matched the worker in the 2b25b545 preview byte for byte.

Median client milliseconds across both imports. ONNX used control then
trial, Torch Export reversed them. Each arm excludes six warmups and
retains eight requests at each input length per import. The same direct
session produces the first token, then 15 more. All 16 IDs matched across
both imports and both workers for every request. The trial reproduced the
[previous native answers](../text-suite/) for both 384-question panels,
in both orders on both imports. The peer engines were not rerun.

| Workload | Input | First control / trial | Next 15 control / trial |
|---|---:|---:|---:|
| SmolLM2 | 16 | 2.207 / 2.236 | 19.045 / 18.645 |
| SmolLM2 | 128 | 2.495 / 2.509 | 19.416 / 19.062 |
| SmolLM2 | 512 | 6.799 / 6.882 | 21.153 / 20.790 |
| Qwen3 | 16 | 4.573 / 4.612 | 53.819 / 53.659 |
| Qwen3 | 128 | 7.301 / 7.585 | 54.262 / 54.227 |
| Qwen3 | 512 | 18.283 / 18.420 | 57.854 / 59.200 |

SmolLM2 decode improved by 1.72–2.10%. Qwen3 regressed by 2.33% on
512-token decode and 3.88% on 128-token first response. The timing
comparison includes all changes in generated machine code. It does not
isolate physical cache hits.

## Reproduction

Use the installed host and original AxonMill optimizer from preview
2b25b545. Restore the saved text-checks selections at capacity 640.
Use a disposable checkout containing this directory. Run from its root on an idle RTX 5060 Ti with CUDA 13, the graph
export environment and the two original local checkpoints. Set WORK to a
fresh temporary directory. The probe uses hard links on one filesystem.
PANEL is the frozen Qwen3 prefix.json used by the external suite.

```sh
D=replays/evidence/graph-checkpoint
E="$D/stream-weights"
git apply "$E/experiment.patch"
export PYTHONPATH=. MUXRT_GRAPH_ARCH=sm_120 MUXRT_CACHE="$WORK/cache"
for s in smol qwen; do
    ck="$SMOL"
    if [ "$s" = qwen ]; then ck="$QWEN"; fi
    "$OPTIMIZER" restore-decoder-v1 --muxrt "$HOST" --optimizer "$OPTIMIZER" \
        --checkpoint "$ck" --capacity 640 --trials "$D/text-checks/$s" --output "$WORK/$s"
done
MUXRT_GRAPH_STREAM_WEIGHTS=0 extensions/graph-cuda/build.sh "$WORK/control"
MUXRT_GRAPH_STREAM_WEIGHTS=1 extensions/graph-cuda/build.sh "$WORK/worker"
python3 -B "$E/bench.py" "$HOST" "$WORK" "$SMOL" "$QWEN" "$WORK/worker"
python3 -B "$E/quality.py" "$HOST" "$WORK" "$SMOL" "$QWEN" "$PANEL" "$D/text-suite" "$WORK/worker"
```

Run `python3 -B replays/evidence/graph-checkpoint/stream-weights/recheck.py`
to verify the archived results without a GPU. Each arm used the same
manifest and weights. Only the worker was swapped in a temporary directory.
This diagnostic does not reselect a plan or certify a replacement release.
A new deployment requires fresh calibration and external qualification.

## Separate prefill experiment

The prefill subdirectory records a different test on unmodified cache
settings. A disposable worker extended decode branch capture to a whole
single-block prompt. This probe only covers the two saved native plans.
It is unsuitable for general deployment, including delegated operations.
To rerun from a clean checkout, use the installed preview worker as
WORK/control. Run `python3 -B "$E/prefill/probe.py" .` in place of applying
the patch, build WORK/worker with the default settings and use bench.py.
The 512-token first response changed from 6.759 to 6.738 ms and from
18.247 to 18.275 ms respectively. No consistent gain was observed.
Only the generation panel was run for this probe.
