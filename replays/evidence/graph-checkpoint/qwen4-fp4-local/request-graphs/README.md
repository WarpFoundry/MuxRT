# Graph choice and repeated greedy answers

All 37 changed Flare answers occurred with the same graph sequence
on both passes. In 31 cases the highest score was unique on both
passes. Correctness changed for 22 prompts, including 19 without ties.
Only three prompts switched graph sequences. Their scores changed but
their emitted tokens stayed the same. Matching graph selection or
changing tie handling alone cannot explain the observed differences.

| Graph capacities, first / second | Pairs | Top-five scores or IDs changed | Winner changed | Winner changed without ties |
|---|---:|---:|---:|---:|
| 128 / 128 | 77 | 0 | 0 | 0 |
| 256 / 256 | 226 | 213 | 32 | 27 |
| 512 / 512 | 72 | 72 | 5 | 4 |
| 512 + 128 / 512 + 128 | 5 | 5 | 0 | 0 |
| 512 + 256 / 512 + 256 | 1 | 1 | 0 | 0 |
| Different sequences | 3 | 3 | 0 | 0 |

The 256-row graph accounted for 32 of the 37 changed answers.
The graph label alone does not identify which internal operation or
runtime state varied. The 128-row pairs provide a control for a
subsequent comparison of repeated 256-row requests.

Flare scored 237 and 245 out of 384. MuxRT scored 245 and missed
13 and 16 correct Flare answers respectively. The [ordered comparison](report.json)
counts 21 distinct misses across either pass, eight common misses and
six common misses with unique reference winners on both passes.
All losses count. There is no release pass or selected reference run.

## Measurement

Run the 384 frozen development questions twice in order against a single
local, instrumented Flare 0.7.8 server. No restart or client warmup
between passes. Each prompt uses the original token IDs, one generated
token, seed zero, top-k 1, top-p 1 and temperature 1. Both passes request
the five highest log probabilities. The [startup record](startup.txt)
includes the number of retained graph costs restored by the scheduler.
This diagnostic compares actual picks with the [archived native
worker](../grouped-strides/). It has no new MuxRT or holdout run and
does not measure speed.

The [observer](../live-bindings/) matches three routed functions per
expert invocation during construction and records successful graph
submissions. The serial client counts observer lines before and after
each completion. Each half-open interval contains one auxiliary launch
and the ordered prefill submissions. The analyzer checks consecutive
intervals, both complete question orders, actual input lengths, the
selected ID against the top scores and the graph catalog. It rejects
gaps, unexpected activity and missing requests.

Each path lists graph row capacities in order. A capacity does not report
how many rows were live. The 512 entry is terminal_prefill512-no-mtp.
The report lists deviations from a simple length rule using the smallest
single graph that fits, after full 512-row chunks. That rule only supplies
a comparison. It does not assign the observed paths. Matching paths
establish the same sequence of routed graph labels. They leave dynamic
data, routing choices and numerical behavior inside a graph unobserved.

The [first mixer comparison](../mixer-stages/) shows that two graph sizes
can give different intermediate values for identical inputs. That isolated
test used the ordinary 512 graph. The live terminal 512 graph has a
different launch sequence. This report does not assume those graphs
are interchangeable.

## Reproduce

Follow the [live binding instructions](../live-bindings/#local-reproduction)
for the verified GB206 deployment, native host control and local server.
Use a fresh empty observer log, one client, no draft tokens, no prefix
reuse and context 2048. Replace the speed and boundary requests with
the following command after the server is ready. Supply the original
development panel and the same log path as the observer.

```sh
bash collect.sh 18873 "$QUESTIONS" "$MUXRT_BIND_LOG" >requests.jsonl 2>profile.json
```

Stop the server and repeat the original shard verification. To analyze
a fresh run, use `bash check.sh "$MUXRT_BIND_LOG" requests.jsonl`.
Run `bash check.sh` here to verify the archived results
and negative controls. No prompts, timing windows, model data or
addresses are needed in the archived request records.
