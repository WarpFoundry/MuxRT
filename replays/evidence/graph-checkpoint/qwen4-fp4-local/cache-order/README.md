# Expert cache scheduling on RTX 5060 Ti

Keep ascending expert order. None of three scheduling trials gave
consistent service gains. All trials start at 841abe4f with the same
[224-job dispatch](../readout-reuse/), [A16 plan](../routed-batches/a16.json)
and original nine shards. They preserve the existing two reader lanes,
placement ranks, output slots and reduction order. Acquisition order
can change which entries survive in the replaceable cache.

* Resident queues GPU hits before everything else.
* Mix gives resident work a head start, then distributes misses across
  the remaining GPU hits in proportion to their assignment counts.
* Cached queues both GPU and host hits before file reads.

Reordering requires host backing, at least eight input rows, slots up
to 8 MiB and a replaceable capacity covering every expert in the layer.
Decode uses the original scheduler but can inherit different cache contents.

## Client medians

Each cell gives TTFT in ms and decode tokens/s over the next 15 intervals.
Each row pools ten measured requests per length from two independent
processes. The first series ran base1, resident1, mix1, mix2, resident2,
base2. The second ran cached1, base3, base4, cached2. Compare within
each series. All 450 requests including warmups matched saved token IDs
and scores. The checkpoint manifest passed before and after testing.

| Series | Schedule | 16 | 128 | 512 |
|---|---|---:|---:|---:|
| 1 | Base | 117.28 / 57.97 | 378.87 / 61.12 | 1,134.31 / 56.33 |
| 1 | Resident | 110.22 / 61.47 | 360.59 / 63.21 | 1,152.24 / 60.14 |
| 1 | Mix | 117.43 / 55.33 | 361.14 / 57.46 | 1,141.65 / 56.26 |
| 2 | Base | 122.26 / 57.53 | 384.82 / 57.70 | 1,182.93 / 58.84 |
| 2 | Cached | 134.60 / 55.77 | 388.20 / 53.33 | 1,183.02 / 56.44 |

Resident improved both short lengths in each process pair, but both
512-token comparisons got slower. Mix1 took 1,406 ms at 512 tokens and
mix2 took 1,131 ms. Cached regressed across lengths in the first pair
and improved in the second. No process was discarded.

## GPU activity at 512 tokens

Separate single CUPTI captures. Expert transfers are 1,769,472-byte
host-to-device copies. The overlap column intersects their intervals
with the union of compute kernel intervals. Idle covers all gaps between
recorded GPU activities. Times in milliseconds.

| Schedule | Transfers | Overlapping transfers | Transfer time | Overlap | Idle | Kernel sum |
|---|---:|---:|---:|---:|---:|---:|
| Base | 494 | 279 | 60.04 | 36.23 | 582.12 | 918.99 |
| Resident | 483 | 94 | 62.54 | 11.82 | 393.40 | 921.71 |
| Mix | 494 | 322 | 61.88 | 43.31 | 232.59 | 924.10 |
| Cached | 493 | 319 | 61.38 | 42.29 | 396.55 | 921.89 |

Only 23.81 ms of the control's active expert transfers fell outside
compute kernels. This figure excludes host preparation and gaps.
The large idle-time differences in individual traces did not predict
untraced service performance. All builds still spent over 900 ms in
prefill kernels. The [independent baseline](../scattered-reads/) remains open.

## Repeat

In separate checkouts of 841abe4f, pipe each compressed patch through
`gzip -dc FILE.patch.gz | git apply`. Mix uses interleave.patch.gz.
Follow the [service and trace procedure](../dense-pairs/). Run
[overlap.sh](../expert-stream/overlap.sh), [gaps.sh](../route-overlap/gaps.sh)
and [waves.sh](../exact-products/waves.sh) with each device JSON and raw TSV.
Hardware identifiers in client records are normalized.

Run `bash check.sh` here to recompute client medians, verify prompts,
IDs and scores and reconcile prefill overlap with busy time. The native
expert replay checks arithmetic and small caches. Full service runs
exercise the large-cache schedule. No new question panels or independent
Flare timings were used to select a production change.
