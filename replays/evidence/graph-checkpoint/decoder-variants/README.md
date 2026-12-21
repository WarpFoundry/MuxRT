# Device-bound incremental decoder choice

The installed memory host and nativeop builder with this revision of
graph/batch.py ran three BF16 greedy deployments on one RTX 5060 Ti.
The two frontend runs used the same standard exports as the
[mixed service](../../pipeline-mixed/README.md). The deployments from
Torch and ONNX had identical manifests, weights and worker digests.
AxonMill 0e70eeb retained the 32-row control in the [joint policy](combined.json).

The [ONNX](onnx.json.gz) and [Torch](pt2.json.gz) samples cover three
prompt lengths (4, 9, 16) in each disjoint panel. Each process warmed up
for a complete pass plus at least 150 ms, then ran nine measured passes.
The first interval includes request transport up to receipt of the first
ID. The next interval includes the resume handshake and 16 more IDs.
The table reports the worst control/candidate median ratio across inputs,
orders and frontend runs. A ratio below one indicates slower execution.

| Prompt block | Session MiB | Screen first | Screen next 16 | Holdout first | Holdout next 16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4 | 1 | 1 | 1 | 1 |
| 16 | 3 | 0.895 | 0.971 | 0.964 | 0.983 |
| 8 | 2 | 0.485 | 0.980 | 0.496 | 0.985 |

All token sequences matched across deployments. NVML sampled 514 MiB
peak per process group for all plans, with 10 ms polling plus explicit
warm and final readings. Short peaks can escape sampling. A 128-row
request produced the same plan as 32 at this capacity and was excluded.
This experiment compares physical plans for one decoder. It does not
establish quality on labelled tasks or parity with an external server.

From the MuxRT root set R to this directory, HOST to the installed
binary, AXONMILL to its independent checkout, EXPORTS to the graph
directory and WORK to an empty temporary directory. Use absolute paths.

```sh
set -eu
for fmt in onnx pt2
do
  "$HOST" import --graph "$EXPORTS/decoder.$fmt" "$WORK/base-$fmt"
  for n in 32 16 8
  do
    python3 -IB "$AXONMILL/axonmill/compilers/prefix.py" "$WORK/base-$fmt" \
      "$WORK/$fmt-$n" --greedy --prefill-rows "$n" --muxrt "$HOST"
  done
  python3 -Bm replays.benchmarks.graph_variants --decoder --host "$HOST" \
    --base "$WORK/$fmt-32" --candidate block16 "$WORK/$fmt-16" \
    --candidate block8 "$WORK/$fmt-8" --screen "$R/screen.json" \
    --holdout "$R/holdout.json" --repeats 9 > "$WORK/$fmt.json"
done
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.select_regions \
  "$WORK/onnx.json" --repeat "$WORK/pt2.json" --max-session-mib 4 > "$WORK/policy.json")
"$HOST" import --graph --select "$WORK/policy.json" "$WORK/onnx-8" \
  "$WORK/onnx-16" "$WORK/onnx-32" --max-session-mib 4
```

To recompute the archived policy without a GPU, decompress both reports
to WORK and run the selector above. The installed command also resolved
the Torch deployment, refused a reduced 3 MiB budget and refused a
modified selected manifest. Both selected deployments reproduced all
holdout IDs with a single 17-token request per input.
