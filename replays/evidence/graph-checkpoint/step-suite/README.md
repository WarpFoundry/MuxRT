# BF16 qualification with stepwise decoder graph updates

MuxRT e8ebb767 and AxonMill 6411a04, RTX 5060 Ti, CUDA 13. Same
[paired workflow](../direct-history-suite/) at capacity 640. Add
`--prefill-rows 512` to the optimizer command to keep prefill fixed.
Both imports tested seven plans on the target GPU with the new
16-token automatic workload. Both checkpoints selected combined_graph.
The native worker updates a single executable at each decode step.

Both imports answered the same 384 questions per checkpoint and
reproduced all archived MuxRT answers from the prior suite. Each peer
ran again. Timing uses the ONNX deployment and both launch orders.
Values are pooled peer latency divided by MuxRT latency for input
lengths 16, 128 and 512. Release checks also inspect each order.
Lost counts questions answered correctly by the peer and missed by MuxRT.

| Checkpoint | Peer | First ID | Next 15 | Correct MuxRT / peer | Lost | Peak MiB MuxRT / peer |
|---|---|---|---|---|---:|---|
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 2.518 / 2.081 / 0.933 | 1.038 / 1.015 / 0.954 | 44 / 43 | 0 | 546 / 634 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 2.331 / 2.164 / 1.077 | 0.919 / 0.955 / 0.890 | 44 / 44 | 1 | 546 / 1218 |
| Qwen3-0.6B | vLLM 0.35.0 | 1.646 / 1.092 / 0.900 | 0.970 / 0.962 / 0.941 | 86 / 87 | 2 | 1474 / 1762 |
| Qwen3-0.6B | SGLang 1.0.0 | 1.392 / 0.979 / 0.859 | 0.923 / 0.940 / 0.898 | 86 / 87 | 1 | 1474 / 2358 |

Neither checkpoint passed. Two SmolLM2 decode comparisons against vLLM
cleared both orders. Both checkpoints still trail vLLM at 512 input
tokens for both phases and SGLang on decode at every length.
See [controlled internal measurements](../decode-step/) for isolation of
the execution change. Separate external runs also reflect timing variation.

## Replay

From MuxRT, set OPTIMIZER to the standalone decoder optimizer.

```sh
D=replays/evidence/graph-checkpoint/step-suite
rc=0
"$OPTIMIZER" check-decoder-suite-v1 --require-selection \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  > replay.json || rc=$?
test "$rc" = 1 && cmp replay.json "$D/suite.json"
```
