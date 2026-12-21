# Measured static CUDA region selection

On 2026-12-21, the [paired custom operator fixture](../native-regions/README.md)
ran on a single RTX 5060 Ti with driver 595.112.07. The memory host used
the nativeop builder with this revision of graph/batch.py installed.
AxonMill 68e84c4 checked the control and two candidates per frontend.
The first candidate replaces nodes n1 and n2. The second also replaces
n3 and n4. Both use demo.square from the same library. Torch and ONNX
produced byte-identical runtime packages. Separate runs exercise variation
between launches of the same deployments.

**The [joint policy](combined.json) retains the original graph.**
The table gives the minimum original-to-candidate median latency ratio
across three inputs and both process orders. The replacement threshold
was 1.03 in both panels. The two-region candidate fell short in one
confirmation run. All reported process-group peaks were 256 MiB and
all session reservations were 1 MiB. The sampling interval was 10 ms
with additional readings after warmup and at the end. Brief peaks may
be missed. This is a small integration fixture without a serving-engine
baseline. Its ratios are not general model speedups.

| Capture | Regions | Screen | Confirmation |
| --- | --- | ---: | ---: |
| ONNX | First | 0.994 | 1.015 |
| ONNX | Both | 1.070 | 1.019 |
| Torch | First | 0.886 | 0.868 |
| Torch | Both | 1.082 | 1.080 |

The initial [ONNX](onnx.initial.json.gz) and [Torch](pt2.initial.json.gz)
runs used two warmup rounds and 17 repetitions. Both would keep the
control. Some processes still showed startup transients. These exploratory
records predate the minimum warmup check and are excluded from the policy.
The final [ONNX](onnx.json.gz) and [Torch](pt2.json.gz) runs used 31
repetitions per case after a complete pass and at least 150 ms of warmup.
The timer covers sending a pre-encoded request to a resident stream through
receipt of the output line. It excludes JSON parsing and process startup.

To reproduce a panel, set HOST, BASE, FIRST and BOTH to absolute paths
for the installed host and the three deployments of one frontend. Run
from the MuxRT root with R pointing at this directory.

```sh
python3 -B -m replays.benchmarks.graph_variants --host "$HOST" --base "$BASE" \
  --candidate first "$FIRST" --candidate both "$BOTH" --repeats 31 \
  --screen "$R/screen.json" --holdout "$R/holdout.json" > replay.json
```

To recompute the archived choice, use an empty directory WORK and run
from AxonMill. The selector does not require a GPU.

```sh
gzip -dc "$R/onnx.json.gz" > "$WORK/onnx.json"
gzip -dc "$R/pt2.json.gz" > "$WORK/pt2.json"
python3 -B -m axonmill.compilers.select_regions "$WORK/onnx.json" \
  --repeat "$WORK/pt2.json" --max-session-mib 1 > "$WORK/combined.json"
cmp "$WORK/combined.json" "$R/combined.json"
```

Use fresh local measurements for deployment. The installed selector
rejected a changed device digest and a modified library in separate tests.
The two single-run choices and the joint choice returned identical answers
on the confirmation inputs through stream --reuse.
