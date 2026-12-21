# Completing a group of native graph turns

The worker defers intermediate CUDA synchronization only inside a direct
single-session command. Each step still commits separately. A final result
copy covers earlier stream work. An unfinished window drains before replying.
An execution failure discards that command and retires its session.

## Reproduction

Use the installed graph builder with the current worker. Build the control
from MuxRT 4a5b3f64 with the same sm_120 flags. Set OLD to its path and HOST
to the current host. Build the [operator fixture](../dynamic-rows/README.md).
With AxonMill 565c4db, run the following from the optimizer checkout using
a new temporary directory WORK and the fixture shared library LIBRARY.

```sh
python3 -B - "$HOST" "$LIBRARY" "$WORK" <<'PY'
from pathlib import Path
import sys
from tests.check_iterations import check
print(check(*map(Path, sys.argv[1:])))
PY
```

Then run from MuxRT with OPT pointing to AxonMill's compilers/prefix.py.

```sh
d=replays/evidence/graph-checkpoint/command-fence
for k in onnx pt2 pt2-native onnx-native; do
  taskset -c 2,4 python3 -Bm replays.benchmarks.graph_iterations \
    "$HOST" "$WORK/$k" "$OLD" "$d/panel.json" --repeats 256 > "$WORK/$k.json"
done
python3 -Bm builders.graph.check_stream_window "$HOST" "$WORK/onnx/package/worker" "$OLD" "$OPT"
```

The checked.json fixture compares dynamic row shapes and mixed iteration
counts with Torch, including 17 and 33 steps across command boundaries.
The native variants replace a region with a trusted library. shared.json
also covers two resident tasks, both length routes and 20 rejected invalid
predictions. The timing runs use the same 8 by 16 input and a 16-turn cap.
Two resident processes alternated panels after a 150 ms warmup. The second
run reversed launch order. Each compressed report stores nanosecond samples.

| Steps | Range of control / candidate median latency across four variants and both orders |
| ---: | ---: |
| 1 | 0.971–1.006 |
| 16 | 1.203–1.391 |
| 17 | 1.197–1.414 |
| 33 | 1.270–1.558 |

An initial unpinned diagnostic showed large variation even for one step.
These are short synthetic workloads with fixed CPU affinity. They do not
establish performance on full diffusion models or external engine parity.
