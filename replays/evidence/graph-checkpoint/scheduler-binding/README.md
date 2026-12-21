# Native scheduler binding

AxonMill 0e7318f wrote the scheduler into each deployment before timing.
The local release host was built with native-chat, the installed CUDA
probe and the nativeop builder with this revision of graph/batch.py.
The [deployment example](deployment-example.json) is metadata only.
Its digest is included in the [selection](policy.json). The host reads
the scheduler from deploy.json. It does not interpret optimizer reports.

The [ONNX](run-0.json.gz) and [Torch](run-1.json.gz) captures selected
two slots on one RTX 5060 Ti. Each order used seven measured repetitions
per case. Use the two normalized bases from the
[decoder competition](../decoder-competition/README.md). Run from the
MuxRT checkout with absolute paths for HOST, WORK and AXONMILL.

```sh
r=replays/evidence/graph-checkpoint/burst-selection
d="$WORK/bound"
PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.compete_decoder \
  --muxrt "$HOST" --base "$WORK/base-onnx" --base "$WORK/base-pt2" \
  --measure replays.benchmarks.graph_variants:compare --repeats 7 \
  --widths 1 2 --scheduler round-robin --max-session-mib 8 \
  --screen "$r/screen.json" --holdout "$r/holdout.json" --output "$d"
unset MUXRT_POLICY EDGE_POLICY
"$HOST" import --graph --select "$d/competition/policy.json" "$d" --max-session-mib 8
python3 -Bm replays.benchmarks.check_bound_scheduler "$HOST" "$d" "$r/holdout.json"
```

The [native replay](verified.json) used a PATH containing only the host
and CUDA probe. Python drove the test outside the service. All 16 run
responses matched the control. A Unix socket request matched the same
input under run. Both explicit conflicts failed before accepting work.
A separate deployment without the scheduler field generated two tokens
under the default, the legacy override and a higher priority MUXRT_POLICY.
This verifies startup and output compatibility, not performance parity.
