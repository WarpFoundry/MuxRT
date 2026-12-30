# Parallel sparse input reads on RTX 5060 Ti

Each prompt grant computes its causal lookup indices once. When at least
1,024 sparse rows are requested, the background reader partitions the
final output arrays into disjoint ranges. The number of readers is
bounded by one per 512 sparse rows and at most eight including the
calling thread. Each reader hints at most 64 rows ahead. All reads
still use checked offsets into the original shards. No additional
weight buffer, shared cache or cross-request state is introduced.

The caller retains the initial history. A read exception prevents any
new history from being returned. Futures finish before the batch is
destroyed. Deferred execution is allowed if threads are unavailable.
The synchronous lookup and single-token path retain one reader.

## Five rounds per service

Run order was base1, pool1, pool2, base2. The same installed execution
descriptor and random token IDs were used for all four processes.
Each round contained two warmups and a timed request at each input
length with 16 generated tokens. The table pools ten measured requests
per length for each build. Paired changes match the process suffix,
round and prompt.

| Input | TTFT ms, base / parallel | Median paired change ms | Faster TTFT | Decode tokens/s, base / parallel |
|---:|---:|---:|---:|---:|
| 16 | 75.40 / 67.85 | +2.02 | 5/10 | 68.51 / 72.45 |
| 128 | 254.29 / 241.22 | −13.68 | 10/10 | 59.75 / 67.72 |
| 512 | 831.62 / 784.84 | −43.87 | 10/10 | 61.70 / 66.93 |

The 16-token requests use one reader in both versions. The base1
median I/O stall there was 119 ms and base2 had 4.9 ms. File cache,
other build work during startup and system load can affect the results.
The decode path did not change. Do not attribute its variation to
parallel prefill. Peak sampled anonymous memory stayed below 6,752 MiB
and reported swap usage was zero. All 180 requests matched the
[original IDs and scores](../native-fp4/). These are MuxRT regressions
only. No independent speed or accuracy claim follows.

## Reproduction

Use 60ba5d6b as base and this commit as parallel. Follow the
[service procedure](../native-fp4/#reproduction) for both builds with
the same 18 GiB memory and 512 MiB swap allowances. Start a fresh worker
per process. The first process for each deployment uses a fresh cache.
Run `bash check.sh` here to validate archived prompts, sequences, scores,
memory pressure and timing summaries. GPU identifiers are normalized.

Run `bash extensions/mixed-moe/check-lookup.sh "$MODEL" "$LAYOUT"` from
the repository root. This compares against the original packed bytes
and independently derived indices. It covers all eight reader counts,
uneven partitions, sequence history, discarded requests, input ownership
and invalid token IDs.
