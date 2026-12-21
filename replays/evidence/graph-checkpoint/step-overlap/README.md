# Decode submission overlap

MuxRT 60af5693, RTX 5060 Ti, CUDA 13, BF16. The native plans from
[graph-prefill](../graph-prefill/) use one updated CUDA executable.
For the next 15 tokens we recorded host time from capture entry to
just before submission, and stream events around each graph launch.
The 14 intervals between these event pairs include event overhead.
The first launch has no preceding gap. Launch spans include all work
and stalls inside each pair. Host work overlaps stream execution.

Medians in ms of per-request totals across eight requests per import,
after six warmups per import. The final column is an earlier uninstrumented
run for context. Probe client latency includes logging at command completion.

| Model | Input | Host preparation | Stream gaps | Launch spans | Client | Earlier client |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 | 16 | 2.681 | 0.011 | 19.150 | 19.926 | 19.818 |
| SmolLM2 | 128 | 2.653 | 0.011 | 19.535 | 20.298 | 20.200 |
| SmolLM2 | 512 | 2.649 | 0.011 | 21.276 | 22.086 | 22.006 |
| Qwen3 | 16 | 2.482 | 0.011 | 52.980 | 53.781 | 53.777 |
| Qwen3 | 128 | 2.468 | 0.014 | 53.534 | 54.384 | 54.266 |
| Qwen3 | 512 | 2.488 | 0.014 | 57.042 | 57.857 | 57.799 |

All 96 measured sequences matched the earlier native runs. Reducing
inter-launch gaps alone has little potential here. The measurements
exclude initial scheduling from stream gaps and do not identify which
intra-graph dependencies or device resources limit performance.
No external engine was rerun.

## Reproduce

Run `python3 -B replays/evidence/graph-checkpoint/step-overlap/recheck.py`
from MuxRT. For a fresh run, set WORK to an empty temporary directory.
Use the same compiler and environment as the release worker.

```sh
mkdir "$WORK/extensions"
cp -r extensions/graph-cuda "$WORK/extensions/"
ln -s "$PWD/src" "$WORK/src"
python3 -B replays/evidence/graph-checkpoint/step-overlap/probe.py "$WORK/extensions/graph-cuda"
(cd "$WORK" && MUXRT_GRAPH_ARCH=sm_120 extensions/graph-cuda/build.sh "$WORK/worker")
```

Use this worker in a disposable install before importing the native
plans per graph-prefill. For each checkpoint export MUXRT_STEP_LOG
pointing at a fresh absolute file. Run phase-layouts/replay.py with
only native as the final variant argument. Compress the log as
MODEL.steps.gz and the replay output as MODEL-timing.json.gz for smol
and qwen. Each log row contains step index, host preparation, preceding
stream gap and launch span in ms. This probe requires exactly 15 decode
steps per continuation and must stay outside release packages.
