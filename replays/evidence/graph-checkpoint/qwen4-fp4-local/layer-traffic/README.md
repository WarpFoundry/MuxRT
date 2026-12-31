# Repeated prefill with the minimum expert pool

The pinned GB206 Flare deployment still produced different top-five scores
when its device pool was reduced to 216 MiB, the minimum accepted here.
All 288 measured requests retained one emitted ID per input and graph
capacity. This experiment isolates score variation. It cannot establish
answer stability across models, release accuracy or speed parity.

## First visible variation

Run the [same alternating schedule](../reference-lengths/) in three fresh
processes. The table gives the first zero-based layer with unequal transfer
counts among repetitions of an identical 129-token input on a single
256-row graph. The final column counts distinct score vectors across all
three runs for that input and graph capacity.

| Input | First | Second | Third | Distinct scores / requests |
|---|---:|---:|---:|---:|
| Repeated ID 198 | 3 | 3 | 3 | 25/25 |
| Question 393 prefix | 7 | 8 | 7 | 14/27 |
| Question 212 prefix | 15 | 15 | 15 | 19/25 |
| Question 393 suffix | 8 | 11 | 8 | 13/25 |

The 141 requests on 128-row graphs gave one transfer vector and one score
vector per input. The 102 requests on 256-row graphs first differed at
or after the first full attention layer. Keep the remaining 45 terminal
512-row observations separate. In the third run the same 129 copies of
ID 198 on the same 512-row graph already differed at layer 1. The first
three counts were 16/21/16, 16/21/16 and 16/20/16. The next diagnostic
should include the first two layers, before full attention at layer 3.

Equal counts can hide different expert IDs and numerical differences.
Two 512-row calls in the second run had the same 40 counts and different
scores. These measurements cannot identify a faulty operation or distinguish
cache hits from routing changes. See the [first](first.json),
[second](second.json), [third](third.json) and [pooled](pooled.json) data.

## Measurement boundary

The [preparation logs](startup.txt) cover two [pilots](pilots.json) and
the three measured processes, in order. Zero device budget was rejected
before serving. The pilots enabled graph tracing, then graph and memory
activity tracing. The latter omitted batched expert copies. All five runs
used the same verified weights, 216 MiB device pool, 17 GiB host budget,
16.88 GiB of RAM extents and one RTX 5060 Ti. Keep these settings separate
from the default performance baseline.

The [collector](batches.inc) records monotonic submission time, batch
count and total bytes for large CUDA transfers. It saves no pointers or
tensor contents. The [aggregator](aggregate.sh) assigns submissions to
40 successive router windows. A window opens at the router launch and
closes at the end of its last expert gather. Require two gathers per
layer and one at the last layer. The counts are units of 1,769,472 bytes.
Their sum matched the independent Flare transfer counter for every
request. Each graph was checked for complete node coverage before
summarizing. Only per-request summaries are retained.

## Replay

Run `bash check.sh` for archived summaries and malformed-input checks.
For a fresh capture use the [verified local core](../gb206-replay/),
its already trusted publisher, the frozen development panel, CUDA 13
and CUPTI. Set CUDA_HOME and CUPTI_ROOT. Use a free loopback port.

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
  bash replay.sh "$FLARE" "$CORE" "$PUBLIC" "$TRUST" "$PANEL" 18487 >run.jsonl
```

Each invocation starts and stops one offline server. Graph choices and
the exact counts can change between runs. The replay rejects incomplete
captures. No MuxRT worker loads the reference runtime.
