# Reading adjacent expert tensors together

MuxRT 1a291303 uses positional scatter reads on a cold expert miss.
It keeps the original task scheduler and the existing staging area.
The reader groups only adjacent payload slices in the same shard, then
directs each slice to its original packed offset. The synchronous and
read-ahead paths share the reader for slots up to 8 MiB. Larger slots
keep bounded streaming. Scalar scale validation, placement, cache hits,
activation precision and CUDA computation are unchanged.

[Header inspection](extents.json) found two contiguous extents per
expert across all 10,240 experts. One holds the three packed matrices
and one holds their three block-scale arrays. Six payload reads per
cold expert become two when the OS returns complete reads. Short reads
can require retries. There is no reduction in payload bytes. Scalar
calibration reads are separate. The native expert test covers a scatter
with reversed destinations, truncated input inside and between slices,
and byte comparisons against six individual reads on five layers.

## Service results

On the RTX 5060 Ti the [A16 plan](../routed-batches/a16.json) and its
package metadata stayed fixed. Each worker process ran five rounds with
two warmups per length and one measured request per length per round.
The table uses 20 measured requests per cell. Values are control
followed by scatter. Decode measures 15 intervals per request.

| Input | Client TTFT (ms) | Decode (tokens/s) | Faster TTFT pairs | Faster decode pairs |
|---:|---:|---:|---:|---:|
| 16 | 135.64 / 114.30 | 57.12 / 62.34 | 15/20 | 16/20 |
| 128 | 429.73 / 406.81 | 54.63 / 57.54 | 12/20 | 13/20 |
| 512 | 1349.13 / 1315.97 | 56.57 / 59.26 | 15/20 | 14/20 |

Order was gather1, base5, base6, gather2, base7, gather3, gather4,
base8. The first pair favored the control at all three TTFT lengths.
First-request times including warmup ranged from 29.7 to 31.2 seconds
for base5–8 and 30.1 to 67.7 seconds for gather1–4. Disk activity and
OS cache state varied. These observations do not establish a startup
improvement. The [report](report.json) also compares matched prompts
within each pair. The matched 512-token TTFT delta was −14.03 ms.

A separate rejected trial used two long-lived reader threads. At 512
tokens median TTFT rose from 1329.84 to 1484.16 ms. Order was base1,
lane1, lane2, base2, lane3, base3, base4, lane4. Use the compressed patch
on d96399cf in a disposable checkout to reconstruct that trial. The
scatter version was built directly from the control without this patch.

## Verification

Use the [service procedure](../lookup-tiles/#reproduction) with one
session and context 2048. From this directory run `bash check.sh`.
It checks all 720 service requests including warmups against the frozen
control IDs and log probabilities, regenerates the report and verifies
continuation scores and the two question sets. The scatter worker
matched all 768 answers (245 development, 248 holdout). Only the
scatter worker repeated the full panels and scored continuation.
The original checkpoint manifest passed before and after testing.

To recompute file adjacency from the repository root, supply the CUDA
build's usual header search paths and set CHECKPOINT to the original
shard directory.

```sh
d=replays/evidence/graph-checkpoint/qwen4-fp4-local/scattered-reads
tmp=$(mktemp -d)
c++ -O2 -std=c++17 -Iextensions/mixed-moe -Isrc/platform/native/include \
  "$d/extents.cpp" -o "$tmp/extents"
"$tmp/extents" "$CHECKPOINT" | cmp - "$d/extents.json"
rm "$tmp/extents"
rmdir "$tmp"
```

## Independent Flare replay

**All three lengths missed the target.** The [same local development
export](../gb206-replay/#independent-preparation) and Flare 0.7.8 binary
ran against worker 1a291303. The 30,720 input scale mismatches in the
export remain unresolved. These numbers are diagnostic. The two archived
Flare answer passes were not repeated. The unchanged MuxRT answers still
miss 20 questions that Flare answered correctly on both passes.

Each cell lists MuxRT followed by Flare. Device prefill and client
statistics are independent medians from two series of five alternating
rounds. Each round used two warmups per length, a single session,
greedy sampling, no draft tokens and no prefix reuse. Decode covers 15
intervals. The generated IDs differed in 11 of 15 measured client pairs,
which can affect decode work.

| Input | Device prefill (ms) | Client TTFT (ms) | Decode (tokens/s) |
|---:|---:|---:|---:|
| 16 | 172.98 / 104.85 | 164.89 / 87.58 | 57.19 / 77.47 |
| 128 | 524.92 / 155.02 | 480.19 / 171.63 | 55.25 / 69.90 |
| 512 | 1740.46 / 278.27 | 1385.41 / 277.42 | 56.54 / 72.64 |

At 512 tokens, median GPU activity occupied 1,159 / 250 ms and gaps
between activities totaled 577 / 28 ms. Activities include copies and
waiting kernels. The median summed host-to-device copy time was 61 / 97 ms.
Copies can overlap kernels. Eliminating all idle time would still leave
a large device gap. Sampled process VRAM peaked at 14,276 / 15,474 MiB
without tracing. The host placements and transports differ as described
in the previous replay. The original manifest passed after each series.

Follow the [GB206 service procedure](../gb206-replay/#reproduction)
with the [recorded binaries](binaries.sha256). From this directory run
`bash ../gb206-replay/check-speed.sh /path/to/q4-speed .` to recheck
the [client medians](pairs/report.json), [resource observations](pairs/resources.json)
and [device medians](device/prefill.json). The compressed per-turn
activity slices cover the first measured request start through the last
arrival and regenerate the full-trace report. The local `check.sh`
checks MuxRT IDs and scores from both series against gather1.
