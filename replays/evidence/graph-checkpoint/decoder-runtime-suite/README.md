# BF16 decoder-runtime qualification, 2026-12-22

Both workloads failed. The suite returned 1 and left the release directory absent.
The shared failures match the [prior comparison](../forward-suite/).
All twelve pooled decode ratios fall below one. Matching the references
requires reducing current next-15 latency by 5.7% to 21.5% across the cells,
with separate checks for both launch orders. The pooled numbers alone cannot qualify a plan.

| Checkpoint | Peer | Correct MuxRT / peer | Lost | First token | Next 15 | Peak MiB MuxRT / peer |
|---|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | vLLM | 44 / 43 | 0 | 2.441 / 2.096 / 0.940 | 0.935 / 0.924 / 0.843 | 546 / 634 |
| SmolLM2-135M-Instruct | SGLang | 44 / 44 | 1 | 2.253 / 1.939 / 1.046 | 0.822 / 0.864 / 0.785 | 546 / 1218 |
| Qwen3-0.6B | vLLM | 86 / 87 | 2 | 1.680 / 1.105 / 0.908 | 0.943 / 0.937 / 0.911 | 1474 / 1762 |
| Qwen3-0.6B | SGLang | 86 / 87 | 1 | 1.465 / 0.985 / 0.881 | 0.897 / 0.916 / 0.871 | 1474 / 2358 |

Ratios divide peer median latency by MuxRT median latency for prompts of
16, 128 and 512 tokens. Lost counts peer-correct answers missed by MuxRT.
Torch and ONNX agreed on all 384 answers per checkpoint. Timing used the
ONNX deployment after verifying the two imports had identical artifacts.
One RTX 5060 Ti ran a single greedy request with BF16 weights and KV,
no pruning, speculation or prefix reuse. The external runs used vLLM 0.35.0
and SGLang 1.0.0 in separate processes. Peak memory uses periodic sampling.

## Reproduction

Use MuxRT f55fcb12 decoder packages built for sm_120 and AxonMill 177379b
with `--decoder-only`. The runtime binary was reused from the preceding
preview build at 402be440. The host and worker digests are recorded in
[suite.json](suite.json). Build each pair with `decoder-v1 --checkpoint`
and `--capacity 640 --auto-tune --max-session-mib 128 --audit-weights --keep-exports --text`.
Both selected combined_contiguous from eight built-in candidates. Other
tests overlapped part of Qwen's internal search. External measurements
started after those tests completed. No external strategy was enabled.
Run the [suite](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#qualify-multiple-checkpoints-on-one-gpu)
with prebuilt pairs named smol and qwen, Qwen as the original tokenizer,
and `--bundle-output`. The reference JIT needs a linkable CUDA runtime.

AxonMill 88fd41e independently reproduced the negative decision byte for
byte from this directory. From the MuxRT checkout use the following.

```sh
D=replays/evidence/graph-checkpoint/decoder-runtime-suite
rc=0
"$VERIFIER" check-decoder-suite-v1 --require-selection \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  > replay.json || rc=$?
test "$rc" = 1 && cmp replay.json "$D/suite.json"
```

Run `bash summary.sh` here to regenerate the historical README rows from
`suite.json`. Each pair lists the external engine first. Multiply MuxRT
first-token time by the recorded latency ratio to recover the peer time.
Divide MuxRT decode throughput by the decode ratio to recover peer throughput.
