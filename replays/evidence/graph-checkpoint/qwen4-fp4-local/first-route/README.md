# Fixed residency by first route

[AxonMill 1dd44b2](https://github.com/WarpFoundry/AxonMill/commit/1dd44b2)
generated the [optional plan](first.json) from the original nine shards with
`--device-mib 14848 --host-mib 7383 --placement min-host --fit-prompt 512 --kv-dtype float8_e4m3fn --moe-prefill nvfp4 --fixed-order first-route`.
The only change from the [control plan](../placement-trials/broad-plan.json)
is the additional routing field. The default still fixes low expert IDs.

Each layer gives the first 158 distinct routed experts permanent slots.
It observes IDs in token and router rank order before coalescing work by
ID. The [older experiment](../placement-trials/#first-touch-placement)
used acquisition order within a chunk, which favored low IDs. The worker
owns each layer's ranks until shutdown. Requests share the resulting
placement, including after cancellation. No token history or scores
are stored in the ranking table. A different initial workload can
produce different residency and timing. The remaining 357 GPU slots
use the existing LRU and 3,920 experts can have host backing.

## Fresh processes on RTX 5060 Ti

Use the [service procedure](../lookup-tiles/#reproduction) with one
deployment per plan and the [same worker executable](binaries.sha256).
Each process runs five rounds with two warmups and one measured request
per length per round. Preserve prompt order including warmups. Cells show
median first-token latency in ms and decode throughput in tokens/s.

| Order | 16 | 128 | 512 | Sampled peak RSS, MiB |
|---|---:|---:|---:|---:|
| base5 | 278.45 / 47.16 | 816.36 / 53.77 | 2738.30 / 44.01 | 5745 |
| first5 | 162.39 / 55.49 | 688.91 / 54.45 | 2198.28 / 48.34 | 3993 |
| firstRepeat | 168.50 / 52.23 | 678.51 / 58.29 | 2236.32 / 47.57 | 3964 |
| baseRepeat | 155.63 / 48.09 | 744.83 / 53.16 | 2338.42 / 44.00 | 5727 |

Both pairs favored first-route for 128 and 512 tokens and for decode.
At 16 tokens the repeat favored ID order for first-token latency. Keep
first-route opt-in. RSS depends on which weights were touched. Both
plans reserve the same host budget. Peak sampled GPU usage was 14,274 MiB.
The resource files count incomplete observations under missing.
Flare timings use a historical diagnostic with speculation and sampling.

## Transfer checks

Separate CUPTI runs covered the first round, first-route then ID order.
The table counts host-to-device copies of one packed expert (1,769,472
bytes). Each cell gives prefill copies followed by decode copies.

| Order | 16 | 128 | 512 |
|---|---:|---:|---:|
| [ID](baseuploads.txt) | 63 / 107 | 173 / 11 | 398 / 19 |
| [First route](uploads.txt) | 64 / 98 | 159 / 12 | 470 / 15 |

The 512-token prefill uploaded more experts with first-route.
Timing depends on the source of a miss and host load as well as total
bytes. The trace cannot identify the source of each transfer. To reproduce
use the [device procedure](../../../../benchmarks/decoder_panel/q4-speed/)
and run `bash uploads.sh "$CLIENT_JSONL" < "$WORKER_TSV"`.
The archived copy records retain measured H2D events only. The checker
reconciles prefill byte totals and counts with the device reports.

Run ./check.sh for the plan, service, trace, continuation and cancellation
checks. All 2,880 measured and warmup positions matched previous IDs and
scores. Run check-plan.sh under extensions/mixed-moe for each generated
plugin directory and check-experts.sh with the checkpoint and layout to
exercise placement under forced eviction. Input digests passed before
and after the first service pair and trace series.

## Frozen question panels

The installed first-route worker completed both [384-question panels](accuracy.json).
The response files matched the archived ID-order worker byte for byte.
Development scored 246/384 and holdout scored 247/384. Relative to the
highest raw score from the signed Flare sampling diagnostic, 18 and 19
correct answers respectively remain missing. Neither the sampling nor
speculation settings qualify for a matched release comparison.

The [development](questions-resources.json) and [holdout](holdout-resources.json)
processes reached sampled RSS peaks of 6,263 and 6,267 MiB, well above
the short service runs. Both peaked at 14,274 MiB of sampled GPU memory.
The summaries report incomplete observations under missing. Source
digests matched again after the reversed pair and both panels.
