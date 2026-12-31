# Does route packing change the result?

The pinned Flare 256-row packer produced **16 different layouts in 16
launches** for each of 78 fixed route lists on the RTX 5060 Ti. The
128-row packer produced one layout per list. No job was lost, repeated
or assigned to the wrong expert. No block changed its owner.

| Rows | Active jobs | Packs with variation | Slot comparisons | Different position | Different tile |
|---:|---:|---:|---:|---:|---:|
| 128 | 39,936 | 0/78 | 599,040 | 0 | 0 |
| 256 | 79,872 | 78/78 | 1,198,080 | 822,289 | 129,138 |

Each comparison uses the first launch of the same pack as its reference.
The counts depend on scheduling. The [recorded rows](placements.txt)
give prompt length, layer, partition, active job count, distinct orders,
position changes and tile changes. The last two fields sum 15 comparisons.
A fresh end-to-end replay again varied all 78 larger packs, with 810,565
position changes and 124,415 tile changes. Both native streams matched
the same pair digest. The 128-row control remained unchanged.

## What the order changes mean

The native replay kept the original token and rank for each output slot.
It varied the order of work inside each expert according to each recorded
layout. The order of expert acquisition and the final rank reduction were
unchanged. Across all 16 permutations for each prompt, every selected
expert and every byte of the 248,320 FP32 output scores matched the
control. The [pair digest](pair.sha256) covers 1,986,560 bytes in
128 then 256 order. No inference path in MuxRT uses Flare code.

The exercise isolates a reproducible source of variation in intermediate
layout. It does not show that the layout changes Flare's output. Testing
that requires the downstream reference projections and sum on fixed
inputs. The [live same-graph winner changes](../request-order/), task
accuracy and the independent performance comparison remain open.

## Reproduce

Run `bash summarize.sh` here for the archived counts. For a fresh run
use the [verified local GB206 core](../gb206-replay/), CUDA_HOME, a
C++17 compiler, libzstd, nlohmann/json and the frozen development inputs.

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
  bash replay.sh "$CORE" "$MODEL" "$LAYOUT" "$QUESTIONS"
```

1. Capture the eight selected expert IDs per token from MuxRT 7fda2af8
   on the 128- and 256-token prefixes of development question 212.
   Only the 39 nonterminal layers process all rows. Split by ID into
   two local ranges of 128 experts, masking other jobs with -1.
   These are fixed native routes, independent of Flare's live cache
   placement and remapping.
2. In a separate process, load only the pinned packing functions at
   kernel ordinal 66 for prefill128 and 66–67 for prefill256, both
   without MTP. Use fresh local buffers, the original launch geometry,
   16- and 32-job tiles respectively, and synchronize after each launch.
   Check every active slot and keep each within-expert order temporarily.
3. Build a test-only native stream executable. Compare one unmodified
   order and 16 reordered passes to the independent capture, including
   all routed IDs and full-vocabulary scores. The script checks original
   shard identity before and after and removes all temporary data.
