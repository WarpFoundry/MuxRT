# Single-token delivery in an autoregressive session

On 2026-12-21 we tested the BF16 graph worker on one RTX 5060 Ti. Both
frontends produced identical worker, weight, manifest and generated ID
digests within each checkpoint. The client waits for each reply before
asking for one more token. Each mode must reproduce all 256 IDs from an
uninterrupted request, including the final chunk.

| Checkpoint | Export | Cumulative bytes | Delta bytes | Cumulative ms/token | Delta ms/token |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | ONNX | 152463 | 11986 | 1.993 | 1.895 |
| SmolLM2-135M-Instruct | Torch | 152463 | 11986 | 1.932 | 2.038 |
| Qwen3-0.6B | ONNX | 109572 | 11652 | 4.499 | 4.534 |
| Qwen3-0.6B | Torch | 109572 | 11652 | 4.380 | 4.347 |

Bytes include all reply lines and delimiters. The continuation interval
starts after receiving the first line and ends on receiving the last.
Packet construction and JSON validation occur outside timing. Each process
warms both modes and runs two ABBA rounds. The median per-token times
vary in both directions. The reduction in reply size is reproducible.
This workload does not establish a speed improvement against another engine.

From the MuxRT checkout, use a matching sm_120 worker, the graph runtime
and AxonMill 1e4ad8e. Set HOST, AXONMILL and CHECKPOINT to absolute paths.
Use one checkpoint at a time.

```sh
set -eu
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.build_optimizer "$work/tool")
python3 -B "$AXONMILL/axonmill/compilers/export_decoder.py" "$CHECKPOINT" "$work" --capacity 320
for fmt in onnx pt2; do
  "$work/tool" decoder-v1 --muxrt "$HOST" --graph "$work/decoder.$fmt" --output "$work/$fmt"
  MUXRT_CACHE="$work/cache" python3 -Bm replays.benchmarks.graph_delta "$HOST" "$work/$fmt"
done
```
