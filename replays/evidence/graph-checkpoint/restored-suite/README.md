# External qualification of restored BF16 previews

MuxRT 70faf922 and AxonMill 4813db6 restored the [two saved preview
selections](../independent-branches/) using the original 94ea4d53
installation and AxonMill 79bc422 planner. The re-exported sources,
selected plan, primary mapping, deployment, worker, weights and manifest
matched each preview. Both tuning runs and the candidate plan list matched
the uncompressed archive bytes. The external comparisons are new.

Single RTX 5060 Ti, BF16, batch one, capacity 640, greedy generation,
no speculative decoding or pruning. Each workload used 384 frozen questions.
Both graph imports were checked in both orders. Timings used ONNX.
The table shows peer latency divided by MuxRT latency at prompt lengths
16, 128 and 512. Each order must also pass. Lost counts questions the peer
answered correctly and MuxRT missed.

| Workload | Peer | First token | Next 15 | Correct MuxRT / peer | Lost | Peak MiB MuxRT / peer |
|---|---|---|---|---:|---:|---:|
| smol | vllm | 2.670 / 2.195 / 0.950 | 1.078 / 1.054 / 0.988 | 44 / 43 | 0 | 546 / 634 |
| smol | sglang | 2.410 / 2.070 / 1.078 | 0.955 / 0.992 / 0.928 | 44 / 44 | 1 | 546 / 1218 |
| qwen | vllm | 1.682 / 1.243 / 0.946 | 0.971 / 0.965 / 0.944 | 86 / 87 | 2 | 1454 / 1762 |
| qwen | sglang | 1.481 / 1.097 / 0.916 | 0.923 / 0.948 / 0.899 | 86 / 87 | 1 | 1454 / 2358 |

First token passed 9/12 comparisons, decode 2/12 and peak memory 4/4.
Both workloads failed qualification. Both missed vLLM at 512 tokens
in both phases and SGLang at all three lengths in decode. Both lost
at least one answer relative to SGLang. No release was promoted.

Set VERIFIER to the decoder-only AxonMill 4813db6 executable.
From MuxRT, reproduce the negative decision offline.

```sh
D=replays/evidence/graph-checkpoint/restored-suite
rc=0
"$VERIFIER" check-decoder-suite-v1 --require-selection \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  > replay.json || rc=$?
test "$rc" = 1 && cmp replay.json "$D/suite.json"
```

For a fresh measurement with the original installation, use the
[qualification environment](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#qualify-multiple-checkpoints-on-one-gpu)
and a new output directory. ORIGINAL is Qwen3-0.6B and OTHER is SmolLM2-135M-Instruct.

```sh
python3 -Bm replays.benchmarks.graph_suite \
  --host "$HOST" --optimizer "$ORIGINAL_PLANNER" --verifier "$VERIFIER" \
  --trials "$D/../independent-branches" --original "$ORIGINAL" --panel "$PANEL" \
  --workload smol "$OTHER" --workload qwen "$ORIGINAL" \
  --vllm "$VLLM" --sglang "$SGLANG" --sglang-path "$SGLANG_PATH" --output "$REPORTS"
```
