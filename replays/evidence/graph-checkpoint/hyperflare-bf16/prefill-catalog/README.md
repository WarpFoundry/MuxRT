# Reference prefill size and repeatability

On 24 December 2026 we tested whether a larger maximum prefill or a
single available prefill size would stabilize Hyperflare 0.7.8 on the
same Qwen3.5-0.8B input IDs. Both experiments keep the
[original 512 comparison](../dual-panel-5ea78f6a/) as a separate
control. Both use a 1,024-token context on one RTX 5060 Ti (16 GiB).

## Results

| Maximum prefill | Panel | MuxRT | Hyperflare | Lost answers | Hyperflare score drift by question ID | Live latency checks | Checks vs archived 512 |
|---|---|---:|---:|---:|---|---:|---:|
| 512 (original) | Development | 109 | 106 | 0 | 4896 | 24/24 | — |
| 512 (original) | Holdout | 112 | 107 | 0 | 4743 | 24/24 | — |
| 1024 | Development | 109 | 105 | 0 | 4900 | 24/24 | 24/24 |
| 1024 | Holdout | 112 | 107 | 0 | 187 | 24/24 | 24/24 |
| 256 | Development | 109 | 105 | 0 | None | 24/24 | 24/24 |
| 256 | Holdout | 112 | 107 | 0 | None | 24/24 | 24/24 |

The 1,024 build still showed different log probabilities on inputs
of 640 and 554 tokens. With 256, all four fresh processes repeated the
reference scores across orders and both imports agreed. The 256 build
changed two development choices and one holdout choice relative to 512.
MuxRT retained the original correct answers, including all 109 required
by the 95 earlier development captures and the paired controls.

The 256 configuration was slower on long prompts. For example, the
first development Torch Export round at 512 tokens took 19.90 ms to
first token on Hyperflare compared with 17.37 ms in the original run.
We keep 512 as the published speed baseline. The 256 result supports
further repeatability tests with a single prefill size. It does not
prove the cause of the drift or qualify an installed release.

## Method

We followed the [BF16 preparation procedure](../rebuilt-cores/) with
the 0.8B text checkpoint at revision
`2fc06364715b967f1860aea9cf38778875588b17`. The recipe used top-k 1,
top-p 1 and zero presence penalty. We changed the export option
`--prefill-chunk-size` and rebuilt each core independently. All 25
weight files matched the original digests. The 1,024 build offered
256, 512 and 1,024 token prefill graphs. The 256 build offered only
256. These are available sizes. We did not trace the scheduler's
actual decisions. Rebuilding can also change kernel selection.

The installed MuxRT 5ea78f6a host used the [0c198afd worker](../causal-first-window/)
with optional views disabled. Both AxonMill 50111a6 exports matched
the original graph checkpoint files. Each panel used two fresh local
Hyperflare processes, one per import. Each ran with a 4 GiB service
limit, one greedy session, BF16 weights and KV, FP32 recurrent state,
verified weights, no persistent scheduler costs, no prefix reuse, no
pruning and no speculation. Requests alternated between engines.

We compared both orders of each 384-question panel and checked that
MuxRT reproduced all choices and log probabilities across imports,
orders and builds. The retention check includes every correct choice
from either reference configuration. A comparison of 24 latencies
per panel uses 16, 128 and 512 input tokens, two rounds, two imports
and two phases (first token and next 15). Each median uses eight
requests after two warmups. The extra comparison against the original
512 timings matches the same positions in the archived rounds.
Those historical timings were measured separately.

## Replay

[Prepare both panels](../../../../benchmarks/decoder_panel/questions/)
and run the following commands in this directory. Each prints the
development comparison, its timing misses, the holdout comparison,
its timing misses and a final boolean. A final false with exit code 1
means a failed comparison. Errors before that line invalidate the replay.

```sh
bash recheck.sh /path/to/questions.json /path/to/holdout.json 1024
bash recheck.sh /path/to/questions.json /path/to/holdout.json 256
```

For live measurements use the
[paired runner](../../../../benchmarks/decoder_panel/run-paired.sh)
with `--base-only --fresh-peer`, the installed host, the paired graph
directories, the prepared weight directory, port 18789, the timing
panel, the question file, its matching BF16 source and an empty
destination path. Use the original launcher settings with the new
core and `--no-scheduler-cost-cache`. The timing panel and source
paths are in recheck.sh. The recorded graph digest identifies a build.
It can change on a new export.
