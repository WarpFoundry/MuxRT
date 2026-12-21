# First autoregressive differences across three engines

Use AxonMill 45f6fda with the [frozen deployment](../deployed-stream/README.md).
From the AxonMill checkout with MuxRT as a sibling, run the following in Bash.
PANEL is the original tokenized prefix.json. CHECKPOINT is the local
Qwen3-0.6B directory. Omit the last line for CPU-only comparison.

```bash
r=../MuxRT/replays/evidence
d=$r/graph-checkpoint/deployed-stream
python3 -m axonmill.compilers.decoder_drift "$r/agent-mix/channel/labels.json.gz" \
  "$d"/{vllm,sglang}-{answers,perf}.json.gz \
  --replay "$CHECKPOINT" "$PANEL"
```

The [report](replay.json) binds the five decompressed inputs in command
order. Indices and steps start at zero. The control scores are computed
by Transformers at the three chosen token IDs. Two local CUDA runs
produced identical JSON. The CPU comparison reproduced all common fields.

Of 28 disputed questions, the peers agreed on 13. MuxRT lost questions
23 and 105 against vLLM and 224 against SGLang. At each of these it
matched the other peer and the uncached BF16 control. Upcasting the
same weights to FP32 recovered only question 23 among those losses.

Seven of 24 generated sequences diverged, one at prefill and six during
decode. At those six first decode differences, each control precision
gave the same winner with a fresh cache and with full recomputation.
This tests the control's cache only. It does not validate native KV
state or identify the cause of the differences. No gate was changed.
