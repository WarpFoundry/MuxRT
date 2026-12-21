# BF16 qualification using deployment defaults

Use the [dual-reference capture procedure](../dual-reference/README.md#reproduce-the-captures)
with the [combined plan](../plan-competition/README.md#external-qualification-at-capacity-640)
and AxonMill 979aa68. Use a matching native host, CUDA probe and graph
builder with sm_120. The local build used the release host and graph
builder files from the packaging script. Both imports matched all 311
checkpoint parameters. Their [audit](audit.json), worker, manifest and
weight bytes were identical. Keep both export files for quality checks.

After importing, copy the [tested deployment](deploy.json) to both
directories in the new benchmark workspace. This sets a limit of 16
stream turns and inherits the launcher CPU mask. Run the performance
and quality commands from the dual-reference procedure with no
`--turns` or `--cpu-placement` options. The benchmark uses only
`muxrt stream deploy.json --reuse` for these packages. The CPU masks
are observed on the host. Turn count is a configured upper bound.

The single-session Qwen3-0.6B test uses a 640-token context and 512
prefill rows, BF16 weights and KV, greedy sampling, no pruning, no
speculation and no cross-request prefix reuse. The 384 questions run
in both orders. Each timed process has six warmups and 24 measured
requests. First token includes delivery. Decode measures the remaining
15 tokens. Memory is sampled at 10 ms intervals and can miss short peaks.

## Recompute from compressed evidence

Use the standalone AxonMill optimizer. No checkpoint, CUDA or reference
engine is needed. From the MuxRT checkout run this with Bash.

```bash
set -eu
D="$PWD/replays/evidence/graph-checkpoint/deployed-stream"
LABELS="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
(
  tmp=$(mktemp -d)
  trap 'rm -r -- "$tmp"' EXIT
  (cd "$AXONMILL" && python3 -Bm axonmill.compilers.build_optimizer "$tmp/tool")
  status=0
  "$tmp/tool" promote-decoder-v2 --details --labels "$LABELS" \
    --candidate deployed "$D"/{vllm,sglang}-{answers,perf}.json.gz \
    > "$tmp/decision.json" || status=$?
  test "$status" = 1
  cmp "$tmp/decision.json" "$D/decision.json"
)
```

## Outcome

The optimizer rejected the release. The run supplying a deployment and
output path returned status 1 and left the release path absent. Replaying
the uncompressed reports without deployment inputs gave an identical
[decision](decision.json).

Ratios divide reference latency by MuxRT latency, pooling both launch
orders. Every order also has to reach parity separately.

| Reference | Input tokens | First token | Decode |
| --- | ---: | ---: | ---: |
| vLLM 0.35.0 | 16 | 1.605 | 0.926 |
| vLLM 0.35.0 | 128 | 1.052 | 0.922 |
| vLLM 0.35.0 | 512 | 0.877 | 0.899 |
| SGLang 1.0.0 | 16 | 1.466 | 0.884 |
| SGLang 1.0.0 | 128 | 0.999 | 0.899 |
| SGLang 1.0.0 | 512 | 0.861 | 0.859 |

Both native imports returned identical answers and scored 86/384. Each
peer scored 87/384. First-token latency failed at 128 and 512 tokens
against both engines when checking each order. All three decode lengths
failed. Recorded peaks were 1634 MiB for MuxRT, 1762 MiB for vLLM and
2358 MiB for SGLang. These results cover one BF16 graph and GPU.
