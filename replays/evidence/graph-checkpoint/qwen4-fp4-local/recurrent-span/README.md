# Recurrent prefill spans on RTX 5060 Ti

The mixed worker now schedules each recurrent head once per tile. Its block
advances up to eight causal rows in order. Each lane owns one FP32 state
column throughout the span. The existing reductions synchronize the block
before the next row reuses shared storage. No additional persistent state,
host transfers or model package fields are required.

Run `bash extensions/mixed-moe/check-kv.sh` to compare the output bytes and
the entire FP32 matrix after each grant from eight rows down to one. The same
inputs were also checked locally against the previous single-step CUDA kernel.
An early variant carrying values in registers failed the previous-kernel test
and was discarded.

## Sequential service runs

The span worker ran first, followed by a clean rebuild of 2e64c5c2.
Both used the [same 512-row plan](../placement-trials/broad-plan.json),
one session and a 2,048-token context. Use the [service procedure](../lookup-tiles/#reproduction)
with the [recorded executables](binaries.sha256). Each of the five rounds
used two warmups per length and one measured request per length.

| Input | Control TTFT, ms | Span TTFT, ms | Control decode, tok/s | Span decode, tok/s |
|---|---:|---:|---:|---:|
| 16 | 200.96 | 160.85 | 54.59 | 55.65 |
| 128 | 795.23 | 764.97 | 52.93 | 58.01 |
| 512 | 2525.09 | 2437.38 | 41.48 | 45.55 |

Machine load varies between runs. Both sampled process trees peaked at
14,274 MiB of GPU memory. The control had seven incomplete observations.
All 90 requests, including warmups, matched the archived IDs and scores.
Scored continuation passed at 16, 128, 512, 513 and 1,009 tokens.
Flare values in the reports use historical sampling and speculation.
Neither the speed nor the quality results establish matched parity.

## Separate CUPTI replay

Compare [device measurements](device.json) with the [earlier trace](../full-dispatch/device.json).
Each complete tile saves seven launches at each of 30 recurrent layers.
At 512 tokens this reduced total launches from 124,893 to 111,453.
The recurrent kernels took 96.16 ms over 1,920 launches, previously
110.77 ms over 15,360 launches. All kernels together took 1,856.65 ms.
Host-to-device bytes were unchanged at all three input lengths.

In this trace 654.04 ms of the 934.72 ms of idle time preceded 1,769,472-byte
expert transfers and 209.02 ms preceded the 8 MiB input transfer. The
[gap table](gaps.tsv) groups intervals by the next activity. It does not
identify the cause of a stall. Use the [CUPTI procedure](../../../../benchmarks/decoder_panel/q4-speed/)
and run `bash ../batched-prefill/activity.sh device.json < "$trace"` from
this directory with the newly generated device.json. Run ./check.sh to
verify the archived summaries.

## Frozen panels

The same installed span binary answered both [384-question splits](accuracy.json).
The complete answer files matched the archived control byte for byte.
Development scored 246/384 and holdout scored 247/384. Compared with the
highest raw score from the signed Flare sampling probe, 18 and 19 questions
respectively still regressed. Both processes peaked at a sampled 14,274 MiB
of GPU memory. The [development](questions-resources.json) and
[holdout](holdout-resources.json) summaries count incomplete samples under
missing. Source file digests passed before the series and after both panels.
