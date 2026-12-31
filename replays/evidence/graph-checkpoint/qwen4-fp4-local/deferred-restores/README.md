# Deferring computation for restored experts

**Keep the existing wave scheduler.** Deferring restored jobs increased
first-step time in all 48 paired observations of 24 distinct development
prompts. The median paired increase was 17.12 ms. Rotating 512-token
requests also took longer in eight of ten pairs.

This trial preserves acquisition order. The [previous experiment](../resident-order/)
acquired permanent hits first. Here the CPU issues each host restore
at its original point, dispatches available experts as it proceeds
and queues dependent jobs at the end of the layer. The first wave
containing those jobs waits on the restore stream. Deferral requires
enough slots to protect every acquisition, BF16 routed inputs and at
least eight rows. Decode and rank reduction keep their original order.
An earlier event wait can protect a smaller set of transfers. These
timings alone cannot identify the cause of the slowdown.

## Native stream measurements

Four processes ran in order base1, trial1, trial2, base2 on the RTX 5060 Ti.
Each used the [same plan](../input-cache/inputs.json) and
[90-request schedule](../restore-counts/). Columns show pooled first-step
medians and median within-pair change in milliseconds. Each pair uses
the same position in the two runs with the same numeric suffix.

| Panel | Tokens | Base | Trial | Paired change | Faster pairs |
|---|---:|---:|---:|---:|---:|
| Repeated | 16 | 29.83 | 29.79 | −0.03 | 6/10 |
| Repeated | 128 | 145.66 | 145.89 | +0.25 | 4/10 |
| Repeated | 512 | 602.28 | 604.19 | +1.42 | 2/10 |
| Changing | 16 | 59.08 | 58.80 | −0.15 | 7/10 |
| Changing | 128 | 200.53 | 201.42 | +2.27 | 2/10 |
| Changing | 512 | 620.44 | 622.52 | +2.59 | 2/10 |
| Development | Mixed | 477.93 | 496.44 | +17.12 | 0/48 |

All 360 requests matched the archived token IDs, winning scores, cache hits,
loads, restore counts and expert bytes. Each process recorded 56,529 prefill
restores. A separate [full-logit pass](../warp-projections/) matched all
1,080 rows. The nine original shards passed identity checks before and
after the series. These native timings include host processing. They
do not establish client TTFT, task accuracy or Flare parity.

Run `bash check.sh` here to reconstruct the patch and check the [paired
report](paired.json). Negative tests alter counters, scores and times.
For a fresh GPU comparison use CUDA_HOME and nlohmann/json headers.
The recorded trial executable is named `route` in build.sha256.

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash replay.sh "$MODEL" "$LAYOUT" "$QUESTIONS"
```
