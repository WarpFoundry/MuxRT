# Two libraries for the same normalized regions

AxonMill c75f138 built independent implementations against the same
[paired Torch and ONNX exports](../native-regions/README.md). The CUDA
fixture used 64 or 128 threads per block. Both offers cover both regions.
A deliberately wrong third implementation failed the screen output check
and appears only in [rejections](rejected.json).

The installed memory host with the nativeop builder and current batch.py
ran on an RTX 5060 Ti with driver 595.112.07. Each measurement used
31 repetitions per input after a full pass and at least 150 ms warmup.
The table gives the minimum original/candidate median elapsed time ratio
over both process orders, inputs and captures. The timer measures resident
request to reply, including transport.

| Library | Screen | Holdout |
| --- | ---: | ---: |
| 64 threads | 0.829 | 1.027 |
| 128 threads | 1.026 | 1.061 |

The [policy](policy.json) kept the original. Neither screen result met
1.03. Holdout results cannot rescue a failed screen. After staging cleanup,
the installed selector accepted the final directory alone and all three
holdout results matched both originals. This small integration test
does not measure serving engine parity. The alternative-wins publication
path was tested with simulated measurements in AxonMill.

## Reproduce

Run from MuxRT with absolute HOST, AXONMILL and fresh WORK paths. Use
an environment with both export dependencies, CUDA and NVML bindings.
Set ARCH to the local CUDA architecture (sm_120 here).

```sh
R=$PWD/replays/evidence/graph-checkpoint/region-selection
(cd "$AXONMILL" && python3 -B -c '
from tests.check_operator_import import check
from pathlib import Path
import sys
check(*map(Path, sys.argv[1:]))' "$HOST" "$WORK")
for n in 64 128; do
  nvcc -std=c++17 -arch="$ARCH" -shared -Xcompiler -fPIC -DDEMO_THREADS=$n \
    -I"$(dirname "$HOST")/../libexec/muxrt-graph" \
    tests/fixtures/graph_operator/provider.cu -o "$WORK/$n.so"
done
PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.compete_regions \
  --muxrt "$HOST" --base "$WORK/onnx" --base "$WORK/pt2" \
  --candidate small "$WORK/64.so" fixtures.native_candidates:square \
  --candidate standard "$WORK/128.so" fixtures.native_candidates:square \
  --candidate wrong "$WORK/128.so" fixtures.native_candidates:incorrect \
  --measure replays.benchmarks.graph_variants:compare --max-session-mib 1 \
  --screen "$R/screen.json" --holdout "$R/holdout.json" --repeats 31 \
  --output "$WORK/final"
"$HOST" import --graph --select "$WORK/final/competition/policy.json" \
  "$WORK/final" --max-session-mib 1
```

To verify the recorded decision offline, decompress [ONNX](run-0.json.gz)
and [Torch](run-1.json.gz) into WORK and run the following from AxonMill.

```sh
python3 -Bm axonmill.compilers.select_regions "$WORK/run-0.json" \
  --repeat "$WORK/run-1.json" --max-session-mib 1 > "$WORK/recomputed.json"
```

Compare the result byte for byte with policy.json in this directory.
