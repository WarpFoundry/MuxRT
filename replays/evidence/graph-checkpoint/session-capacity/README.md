# Four resident sessions with two execution lanes

MuxRT 2f077edc, AxonMill 2be580a, RTX 5060 Ti, BF16, 160 token capacity.
Rebuild both graph frontends from the same checkpoint. Use the installed
CUDA graph builder. Set HOST and AXONMILL to absolute paths and WORK
to an empty directory. Run from MuxRT with CHECKPOINT pointing to
each of the two models in turn, using fresh output directories.

```sh
python3 "$AXONMILL/axonmill/compilers/build_optimizer.py" "$WORK/optimizer"
python3 "$AXONMILL/axonmill/compilers/export_decoder.py" "$CHECKPOINT" "$WORK/export" --capacity 160
for f in onnx pt2; do
  "$WORK/optimizer" decoder-v1 --muxrt "$HOST" --graph "$WORK/export/decoder.$f" \
    --output "$WORK/$f" --batch-size 2 --max-sessions 4 --feedback --max-session-mib 512
done
python3 -m replays.benchmarks.graph_sessions "$HOST" "$WORK/onnx" "$WORK/pt2"
```

The isolated service completes each of five requests before the next
starts. A new service holds requests 0 through 3 after the first token,
cancels 1 and opens 4. Resource snapshots must show exactly the expected
owners at both boundaries. All four clients resume together. Each
18-token result must equal its isolated control and no session owner may
remain. Across imports, the harness compares worker and weight digests,
session limits, step widths and control outputs. Source mappings must differ.

| Model | Per-session MiB | Four slots MiB | Results | Inspected workspaces |
| --- | ---: | ---: | --- | --- |
| SmolLM2-135M-Instruct | 10 | 40 | [service](smollm2.json) | [plans](smollm2-choice.json) |
| Qwen3-0.6B | 38 | 152 | [service](qwen3.json) | [plans](qwen3-choice.json) |

On each import 64 of 68 decode positions ran at width two and four at
width one. Scheduling order may vary. For SmolLM2, repeating the feedback
build from its unplanned ONNX base with a 39 MiB session budget rejected
all candidates without publishing a directory. At 40 MiB it reproduced
the manifest. These amounts exclude weights and other allocations.
This exercises input waits, cancellation and slot reuse. It does not
measure throughput, forced eviction or preemption under memory pressure.
