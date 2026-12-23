# Prefill graph workspace on RTX 5060 Ti

MuxRT d1987091, default multi-architecture hybrid worker, 10066887 host,
direct import of the same Qwen3.5 BF16 weights as [tied rows](../tied-rows/).
Full layer views, one session, 1024 positions, greedy top-1, no pruning,
draft or prefix reuse. All times below are service medians in milliseconds.

| Size | Input | First, run 1 | First, run 2 | Decode 15, run 1 | Decode 15, run 2 |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 4.73 | 4.81 | 48.74 | 48.89 |
| 0.8B | 128 | 5.88 | 6.11 | 49.09 | 49.17 |
| 0.8B | 512 | 15.87 | 16.30 | 50.11 | 50.06 |
| 2B | 16 | 10.17 | 10.26 | 112.41 | 112.59 |
| 2B | 128 | 11.83 | 12.16 | 112.60 | 112.62 |
| 2B | 512 | 36.08 | 36.28 | 113.33 | 113.39 |
| 4B | 16 | 23.42 | 23.48 | 272.08 | 271.96 |
| 4B | 128 | 29.80 | 29.86 | 272.46 | 272.52 |
| 4B | 512 | 84.82 | 85.03 | 275.05 | 274.94 |

## Scope

The hybrid worker on SM120 reserves at most the device's persisting L2
limit and maximum policy window. The graph only hints its scratch prefix
when the planned bytes for the current row count exceed L2. Here L2 is
32 MiB and the persisting limit is 20 MiB. Only 4B at 512 crosses the
threshold in this timing panel. Decode graphs receive no hint. The
reservation is context-wide and restored when the worker is destroyed.

An exploratory SM120 build with a 20 MiB stream and graph hint measured
84.72 and 84.75 ms for 4B at 512, versus 85.34, 85.59 and 85.29 with
hints off. A stream-only trial measured 85.41. The table uses separate
runs of the default multi-architecture build with graph hints only.

For 2B and 4B, comparing run 1 to archived order 1 and run 2 to archived
order 2 gives 12/12 per size against [Hyperflare](../direct-2b-4b/).
No new live pairing, device interval or memory peak was measured. The
smallest 4B long-input lead was 0.09 ms. All original answer losses
remain. This is a regression check and cannot qualify a release.

## Recheck

Run `bash check.sh` to recompute the table from the six timing
traces, compare all 2,880 generated IDs and log probabilities with previous
captures, verify the archived stream hashes and check both historical
latency comparisons per input and order.

To repeat, use the [solo client](../direct-2b-4b/solo.patch) with the
following line immediately after `first := timing()` in solo.go.
Save as speed.go and build with Go. See [hashes](binaries.sha256).

```go
    check(json.NewEncoder(os.Stdout).Encode(first));return
```

Run twice per import in separate processes with the original arguments,
six warmup requests and eight measured requests at each length. Combine
the two JSON arrays using `jq -sc . first.json second.json | gzip -n`.
For a separate correctness run, use the direct arm of the
[import replay](../../import-replay/replay.sh) with the new worker.
Compare the complete output to the uncompressed prior capture for each
size and check the new files against [direct.sha256](direct.sha256).
