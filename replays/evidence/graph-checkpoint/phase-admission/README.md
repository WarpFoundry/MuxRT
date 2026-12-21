# CPU state accounting and observed decoder latency

MuxRT 7c5e6282, AxonMill 233292d, RTX 5060 Ti. We tested a shortcut on
cached phase admission. When the phase peak fit alongside every live
lease, the candidate skipped sorting and summing committed state
addresses. It retained the full check under pressure. Neither state
shape checks nor position guards changed. The patch stays out of the
runtime because the paired screen failed.

Compile [phase_lookup](../../../benchmarks/phase_lookup.cpp) with
`g++ -std=c++17 -O3 -Isrc/platform/native/include` against each tree.
Run on CPU 2 in ABBA order three times per layout, using `--reverse` for
reverse allocation order. Each invocation measures 20,000 hits per size.
Both versions accept a cache that can be discarded and reject the same
allocation once committed. Median times for 61 states in lookup.json were
257.8 to 111.2 ns in order and 378.2 to 110.1 ns in reverse order.

For the GPU comparison use the [session cache procedure](../session-cache/)
with the fixed [event trial](../event-trials/) policies and audits.
Build both sm_120 workers from the same checkout, applying
`gzip -dc planner.diff.gz | git apply -` in the candidate tree only.
The ONNX package used the candidate, the Torch export package used the
control. Swap their measurement roles for the reverse run. Each ratio
below divides pooled control latency by candidate latency for the 15
tokens after the first. No peak memory difference was observed.

| Checkpoint | 16 | 128 | 512 |
|---|---:|---:|---:|
| Qwen3-0.6B | 1.00056 | 1.00117 | 1.00104 |
| SmolLM2-135M-Instruct | 0.99936 | 1.00269 | 0.99948 |

The differences do not establish an end-to-end improvement. Some launch
orders regressed. No external engine comparison or task scoring was run.
Replay from this directory with a decoder-only AxonMill executable.

```sh
status=0
"$OPTIMIZER" screen-workers-v1 --pair qwen-forward.json.gz qwen-reverse.json.gz \
  --pair smol-forward.json.gz smol-reverse.json.gz > "$WORK/result.json" || status=$?
test "$status" = 1 && cmp "$WORK/result.json" screen.json
```
