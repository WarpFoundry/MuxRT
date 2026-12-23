# BF16 release check after original forward capture

Both checkpoints failed on 2026-12-21. MuxRT 7ae3a710 ran the native host,
builder and CUDA worker with the existing decoder-memory-27138b8 probe.
AxonMill 6856004 captured each original forward and chose
`combined_contiguous` for both workloads. Run `decoder-v1` for each checkpoint
with `--capacity 640 --auto-tune --max-session-mib 128 --audit-weights
--keep-exports --text`, then use the [suite runner](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/graph_suite.py)
with [prebuilt pairs](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#qualify-multiple-checkpoints-on-one-gpu)
and `--bundle-output`. No bundle was promoted.

One RTX 5060 Ti ran one greedy request at a time with identical BF16 weights
and KV, no pruning, speculation or prefix reuse. Both frontends agreed on
all 384 answers per checkpoint. After identity checks, ONNX supplied the
timings. Ratios divide pooled reference latency by MuxRT latency for 16,
128 and 512 prompt tokens. Each order must also pass independently.
Decode covers the next 15 tokens. Lost counts questions the peer got right
and MuxRT missed.

| Checkpoint | Peer | Correct native / peer | Lost | First token | Decode | Peak MiB native / peer |
| --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 44 / 43 | 0 | 2.581 / 2.209 / 0.970 | 0.932 / 0.922 / 0.840 | 546 / 634 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 44 / 44 | 1 | 2.433 / 2.165 / 1.102 | 0.825 / 0.872 / 0.788 | 546 / 1218 |
| Qwen3-0.6B | vLLM 0.35.0 | 86 / 87 | 2 | 1.654 / 1.079 / 0.904 | 0.941 / 0.934 / 0.914 | 1474 / 1762 |
| Qwen3-0.6B | SGLang 1.0.0 | 86 / 87 | 1 | 1.441 / 0.971 / 0.860 | 0.895 / 0.914 / 0.870 | 1474 / 2358 |

The decoder-only AxonMill 000fd84 verifier reproduced suite.json byte for
byte. Exit code 1 indicates failed qualification. This separate build also
created a fixed-plan capacity-128 native bundle from SmolLM2 and streamed
12 tokens without Python. That smoke test used no performance gate.

```sh
D=replays/evidence/graph-checkpoint/forward-suite
"$VERIFIER" check-decoder-suite-v1 --require-selection \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen"
```
