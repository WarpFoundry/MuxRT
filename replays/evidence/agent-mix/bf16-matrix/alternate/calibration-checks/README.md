# Reference checks outside layout measurements

Host 03007d14, stock dense CUDA worker from 1cf98abf, RTX 5060 Ti,
SmolLM2-1.7B-Instruct, full BF16 reductions, four sessions, 5328 MiB.
The [reference](../completion-slack/answer/sglang.json.gz) is the SGLang
1.0.0 replay of the same checkpoint and request (seed 20261217, add/1).
All reference probes agree on the five IDs 33, 34, 38, 39, 33.

Both workloads time one unrelated solo request with two outputs.
The first check sends four requests together, each with a different
prefix length. Subsequent checks repeat each boundary individually.
For boundary i and endpoint n the request appends the first i IDs
to the 57-token prompt and checks the remaining n−i predictions.

* [Through token four](through-4.json) succeeded. All five candidates
  in the [report](report.json) contain only one timing batch of width one.
* [Through token five](through-5.json) failed at the first check on the
  primary base layout, [request 6](rejection.txt). Six timed-workload
  submissions including warmup precede the first check. The SHA-256
  of the existing layout file was unchanged after rejection,
  `fc04618a81de0142ea3160b9dd0a3865145fbe3f32d32fa5b630caffd0dbf0b2`.

This tests publication behavior. The [projection experiment](../phase-parity/README.md)
did not restore the fifth prediction. This reproducer should be revisited
when the answer changes. It cannot establish overall accuracy or speed.

With BIN pointing to the release host and DEPLOY to the four-session
deployment above, use a fresh cache so this test cannot replace a
normal calibration.

```sh
set -eu
D=replays/evidence/agent-mix/bf16-matrix/alternate/calibration-checks
tmp=$(mktemp -d)
export MUXRT_CACHE="$tmp/cache"
"$BIN" tune "$DEPLOY" "$D/through-4.json" > "$tmp/report"
jq -e '[.samples[],.smaller_profile,.smaller_layouts[]] |
  length==5 and all(.batch_width==1 and (.batches|length)==1)' "$tmp/report"
sha256sum "$MUXRT_CACHE"/layout-timings/* > "$tmp/before"
if "$BIN" tune "$DEPLOY" "$D/through-5.json" 2>"$tmp/error"; then exit 1; fi
grep -F 'differs from expected_output' "$tmp/error"
sha256sum -c "$tmp/before"
```
