# Native BF16 prefix replay

MuxRT 76b25f94 and AxonMill 3eb2aaf, GeForce RTX 5060 Ti, sm_120.
These checks compare outputs within MuxRT. They do not measure latency.

## Installed release check

The [Qwen3-0.6B](qwen.json) and [SmolLM2-135M-Instruct](smol-chat.json)
reports used graph capacities 640 and 160 respectively. Each frontend
generated 18 tokens from 15 input IDs. All 17 fresh one-token requests
matched decode on each frontend, including across 16-row pages.
The last request contains 32 tokens. Repeat, split prompt and split
generation checks also passed. The two checkpoints use different prompts.
The SmolLM2 prompt uses the chat template because consecutive small
integer inputs produced an uninformative repeated token.

From MuxRT with absolute paths for AXONMILL, HOST, WORK and CHECKPOINT,
use a fresh WORK per checkpoint, set REPORT to the corresponding stored
JSON and CAPACITY as above. Use Bash and the CUDA graph builder.

```bash
python3 "$AXONMILL/axonmill/compilers/build_optimizer.py" "$WORK/optimizer"
python3 "$AXONMILL/axonmill/compilers/export_decoder.py" "$CHECKPOINT" "$WORK/export" --capacity "$CAPACITY"
read -ra prompt <<< "$(python3 -c 'import json,sys;print(*json.load(open(sys.argv[1]))["inputs"]["first"]["token_ids"])' "$REPORT")"
python3 -S -m replays.benchmarks.graph_release "$HOST" "$WORK/optimizer" \
  "$WORK/export/decoder.onnx" "$WORK/export/decoder.pt2" \
  --prompt "${prompt[@]}" --count 18 > "$WORK/release.json"
"$WORK/optimizer" verify-decoder-v1 "$WORK/release.json" --require-prefix-replay
```

## Frozen trajectory comparison

Rebuild the [deployed plan](../deployed-stream/README.md) separately
for Qwen3-0.6B including its deploy.json. The release smoke test above
uses the portable planner defaults instead. Run with WORK pointing to
the directory containing both audited deployment folders.

```bash
for f in onnx pt2; do
  python3 -m replays.benchmarks.graph_kv_replay "$HOST" "$WORK/$f" "$CHECKPOINT" \
    "$WORK/$f-audit.json" replays/evidence/graph-checkpoint/deployed-stream/vllm-perf.json.gz \
    > "$WORK/$f-scores.json"
done
cmp "$WORK/onnx-scores.json" "$WORK/pt2-scores.json"
```

Both runs produced the same [report](scores.json). The new host and
worker hashes differ from the historical binaries. The graph, plan,
weight audit and stream policy matched. All 24 native trajectories
reproduced the frozen IDs. Each frontend checked 24 first tokens and
360 decode positions. The ordered top eight BF16 scores and IDs always
matched fresh prefill. An additional 256 positions per frontend used
the original prompt length as the prefill block limit for the shorter
inputs. At length 512 the default already has this boundary.

This checks visible outputs on one active sequence. It does not compare
every logit, raw KV bytes, simultaneous sessions or preemption.
