# Full-panel decoder controls

On 2026-12-22 AxonMill b5957ee replayed all 384 questions for each
checkpoint on an RTX 5060 Ti. The three engine columns below use the
[frozen BF16 comparisons](../live-calibration/). The other two use
uncached Transformers eager attention, scoring all vocabulary tokens.
FP32 upcasts the same BF16 weights and is only a diagnostic.

| Checkpoint | MuxRT | vLLM | SGLang | BF16 control | FP32 control |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 44 | 43 | 44 | 43 | 43 |
| Qwen3-0.6B | 86 | 87 | 87 | 84 | 87 |

MuxRT retained every correct BF16 control answer but differed on 8 and
20 token IDs respectively. Even where all three engines agreed, the
BF16 control chose a different token on 2 and 7 questions respectively.
No inference about identical intermediate values follows from the totals.

At every peer-correct loss MuxRT matched both the other peer and the
BF16 control. FP32 recovered SmolLM2 index 217 and Qwen3 index 23,
missed Qwen3 indices 105 and 224, and lost three answers MuxRT got
right across the two panels. Neither precision resolves the release gate.
These are single-token questions. They do not test native decode KV reuse.

Run from the MuxRT checkout with the original tokenized PANEL, local
SMOL and QWEN checkpoints, AXONMILL checkout and an empty WORK directory.
The two gzip files contain full control IDs, engine comparisons and
hashes of the five decompressed inputs per checkpoint.

```bash
set -e
python3 -Bm replays.benchmarks.graph_panel "$PANEL" "$QWEN" "$SMOL" "$WORK/converted"
root="$PWD/replays/evidence"
for name in smol qwen; do
    ref="$root/graph-checkpoint/live-calibration/$name"
    labels="$root/agent-mix/channel/labels.json.gz"
    panel=$PANEL
    model=$QWEN
    if [ "$name" = smol ]; then
        labels="$ref/labels.json.gz"
        panel="$WORK/converted/panel.json"
        model=$SMOL
    fi
    (cd "$AXONMILL" && python3 -Bm axonmill.compilers.decoder_drift "$labels" \
        "$ref"/{vllm,sglang}-{answers,perf}.json.gz --full-panel --replay "$model" "$panel") > "$WORK/$name.json"
    gzip -dc "$root/graph-checkpoint/full-panel-control/$name.json.gz" | cmp - "$WORK/$name.json"
done
```
