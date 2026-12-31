# Retaining host-backed experts across layer scans

In the [preloaded plan](../input-cache/inputs.json), first use fixes
158 of 256 experts per layer. The other 98 have host images. The old
shared LRU has 357 slots across all 40 layers. A scan through one prompt
can evict experts needed by the next request.

Reserve enough shared slots for one layer's complete host-backed set.
Distribute the remaining slots evenly, leaving the remainder in the LRU.
This gives each layer up to six retained images and leaves at least 117
shared slots. The fixed set, host images, GPU pool and original tensors
are unchanged. Small grants and non-preloaded plans keep the original
policy. Retention starts only after every layer has staged its images.

At the end of a routed batch the layer multiplies each integer score by
7/8, rounds down, and adds eight for every distinct nonfixed expert used.
Repeated assignments in one batch count once. Among current and retained
experts choose the highest scores, breaking ties by retention then ID.
Moving a slot between the lists copies no weights. Scores live in the
worker and never affect routing or token selection.

## Native comparison

The 90-request [restore probe](../restore-counts/) supplied the routing
trace used to explore policies. The replay on that schedule is an in-sample
check. A fresh candidate process ran before the 317f9c50 control. Each
timing pair gives median first step in ms and tokens/s over 15 subsequent
steps, using five measured requests per length. The 24 development prompts
generate only one token. Native harness timings include host readback.
These are internal comparisons on one RTX 5060 Ti, outside the release
benchmark.

| Input | Control | Retained |
|---|---:|---:|
| Repeated 16 | 30.51 / 75.66 | 30.43 / 75.75 |
| Repeated 128 | 147.30 / 72.97 | 147.80 / 74.01 |
| Repeated 512 | 608.94 / 67.48 | 607.05 / 69.04 |
| Changing 16 | 58.17 / 72.00 | 60.57 / 71.53 |
| Changing 128 | 205.63 / 69.68 | 196.61 / 70.20 |
| Changing 512 | 633.56 / 67.01 | 622.42 / 67.62 |
| Development subset | 485.08 | 442.64 |

Including warmups, [prefill restores](report.json) fell from 56,529 to
50,828 and decode restores from 3,979 to 3,721. Changing short requests
regressed in both metrics. Repeated 128-token first steps were slightly
slower. Small changes need more service runs to distinguish from noise.

## Correctness and wider replay

The two [raw](base.sha) [digests](candidate.sha) cover 1,080 rows of
248,320 FP32 scores per build, including all 15 decode intervals for each
16-token generation. Hashes and byte counts match, including a third run from a fresh default build. GPU pool high water
remained at 14,892,503,200 bytes. The [expert test](experts.json) also
exercised a tight grant, a scan across three layers, and re-eviction after
returning a retained slot to the LRU.

A separate candidate process repeated the [full control schedule](../aligned-prefill/)
including all 384 development prompts. The [comparison](panel.json)
found identical generated IDs and winning scores. Development accuracy
remained 245/384. Median first step moved from 472.02 to 437.51 ms and
316 requests were faster. For the 360 prompts outside the initial 24 the
medians were 467.90 and 436.92 ms. The control came from the earlier run.
Background builds overlapped part of this candidate run. Use these figures
as diagnostics. No holdout questions were used.

## Reproduction

Run `bash check.sh` to recompute the comparisons from the archived logs.
Use this revision, CUDA_HOME and nlohmann/json in the compiler include
path for a new GPU run. The raw stream is hashed as it arrives.

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash replay.sh "$MODEL" "$LAYOUT" "$QUESTIONS"
bash ../../../../../extensions/mixed-moe/check-experts.sh "$MODEL" "$LAYOUT"
```

## Installed service

Use `bash extensions/mixed-moe/build.sh --retain-experts "$PLUGINS" "$PLAN"`
with a preloaded plan to opt in. The flag reproduced the measured worker
binary byte for byte. Default builds keep shared LRU eviction because the
shortest requests regressed. Eligibility also requires enough shared
slots for a full layer before retention.

Each process ran five rounds of two warmups and a measured request per
length, with 16 generated tokens. Order was control, retained, retained,
control. All 2,880 generated IDs and log probabilities reproduced the
frozen service trace. Values are pooled medians across ten measured
requests per length, control / retained. The last column counts lower
retained TTFT for matched sample and round IDs.

| Tokens | Device prefill ms | Client TTFT ms | Decode tokens/s | Lower TTFT |
|---:|---:|---:|---:|---:|
| 16 | 56.88 / 66.79 | 57.33 / 67.14 | 68.64 / 69.99 | 1/10 |
| 128 | 207.66 / 200.77 | 208.12 / 201.23 | 69.72 / 70.46 | 9/10 |
| 512 | 636.32 / 627.79 | 636.81 / 628.39 | 68.06 / 68.44 | 8/10 |

The [paired report](service/paired.json) also shows the median within-pair
TTFT difference, which can differ from subtracting pooled medians. Run
`bash check-service.sh` to check all four archives and pressure summaries,
or `bash service.sh "$MODEL"` to rebuild and run locally. Public logs
replace GPU UUIDs with zeros. Neither comparison establishes Flare parity.
