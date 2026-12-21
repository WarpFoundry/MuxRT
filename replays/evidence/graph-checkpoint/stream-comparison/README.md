# BF16 decoder qualification across deployment policies

Neither candidate qualified. Keep the inherited CPU mask as the default.
Both exports and both policies gave identical native answers and generated
sequences. Each scored 86/384 against 87/384 for both peers. Decode stayed
below parity. Changing CPU placement alone did not resolve the gap.

Follow the [paired build and capture procedure](../paired-stream/) on
the same RTX 5060 Ti with Qwen3-0.6B and two independent output folders.
Use MuxRT 2df3df1c, a clean sm_120 worker and AxonMill a6527d5.
Add `--cpu-placement inherit` or `--cpu-placement pair` to the build.
Both use `--stream-turns 16`. Run the external references with Ninja and
the CUDA runtime library available in both cases. The initial inherited
vLLM run lacked Ninja on PATH and was replaced with a matching capture.

The [decision](decision.json) uses AxonMill 29dff77. It checks both
candidates against both peers. Only the original host was timed.
For a separate functional check run graph_release again with
`--runtime-host` pointing to MuxRT da8b2ceb. The revised host reproduced
the full native replay for each package. Neither capture measures a speed
change attributable to the revised host.

Recheck from the MuxRT root with the two standalone AxonMill executables
as BUILDER (a6527d5) and SELECTOR (29dff77).

```bash
set -eu
D="$PWD/replays/evidence/graph-checkpoint/stream-comparison"
for report in "$D"/{inherit,pair}/{probe,revised}.json
do
  "$BUILDER" verify-decoder-v1 "$report" --require-pair --require-prefix-replay
done
(
  tmp=$(mktemp -d)
  trap 'rm -r -- "$tmp"' EXIT
  rc=0
  "$SELECTOR" promote-decoder-v2 --details \
    --labels replays/evidence/agent-mix/channel/labels.json.gz \
    --candidate inherit "$D"/inherit/{vllm,sglang}-{answers,perf}.json.gz \
    --candidate pair "$D"/pair/{vllm,sglang}-{answers,perf}.json.gz \
    > "$tmp/check.json" || rc=$?
  test "$rc" = 1
  cmp "$tmp/check.json" "$D/decision.json"
)
```
