# Incremental prompt ownership

MuxRT 2cf0f01d and the d16c361a control ran on one RTX 5060 Ti. Both used
the same native host and independently rebuilt CUDA workers. AxonMill
81dd1a1 exported the two local BF16 checkpoints at capacity 640. For each
format import the corresponding [combined_contiguous plan](../blocked-prefill/)
using the decoder builder and `muxrt import --graph SOURCE OUT --plan FILE`.
Name the private deployment directories smol-onnx, smol-pt2, qwen-onnx
and qwen-pt2 under WORK. Both imports of each checkpoint produced identical
weight files and native manifests.

Run from the MuxRT checkout on the build machine.

```sh
PYTHONPATH=. python3 -B replays/evidence/graph-checkpoint/prompt-segments/replay.py \
  "$HOST" "$OLD_WORKER" "$NEW_WORKER" "$WORK"
python3 -Bm builders.graph.check_generation "$HOST" "$NEW_WORKER" --optimizer "$PREFIX_PY"
python3 -Bm builders.graph.check_stream_window "$HOST" "$NEW_WORKER" "$OLD_WORKER" "$PREFIX_PY"
```

PREFIX_PY is AxonMill's axonmill/compilers/prefix.py. The [generation
checks](generation.jsonl) cover both append and full replay. The
[window checks](window.json) cover page crossings, shared plans, rejected
inputs and invalid predictions. The two real checkpoints generated the
same 32 IDs within each checkpoint across both imports and workers, using
one 512-token prompt, 32 successive 16-token prompt segments, or one
generation ID per response. Streaming uses a delta cursor. The harness
compares prompt segmentation with an uninterrupted 16-row block control.

Median milliseconds for the next 31 individual client continuations after
the first ID, eight samples after two warmups per worker and format.

| Checkpoint | ONNX old / new | PT2 new / old |
|---|---:|---:|
| [SmolLM2-135M-Instruct](smol-stream.json) | 65.98 / 66.27 | 66.41 / 66.69 |
| [Qwen3-0.6B](qwen-stream.json) | 135.92 / 138.50 | 132.88 / 138.60 |

There is no consistent latency improvement across orders. This change
bounds the prompt IDs copied at each successful incremental input boundary.
It leaves GPU KV allocation and the external release criteria unchanged.
