# Page-locked host experts with preloaded weights

Use [this preloaded profile](plan.json) as an opt-in latency configuration
on the tested RTX 5060 Ti. Keep the pageable profile available. Every
measured request reached its first token sooner, but the 128-token
median decode rate fell 4.8%. No release comparison with Flare is implied.

## Installed service

One worker binary ran base1, pin1, pin2 and base2 with the same host and
client. See [binary hashes](service/binaries.sha256). Within each process
each of five rounds included two warmups and one measured request per
length. All 180 requests matched the frozen MuxRT token IDs and returned
log probabilities exactly. These requests do not replace the full
development and holdout panels.

[Paired medians](service/paired.json) use ten measurements per length
per configuration. The first value in each cell uses pageable memory.
The second uses the full pin budget. Decode covers 15 intervals.

| Tokens | Device prefill ms | Client TTFT ms | Decode tokens/s | Faster TTFT |
|---|---:|---:|---:|---:|
| 16 | 54.97 / 39.00 | 55.40 / 39.44 | 71.72 / 76.54 | 10/10 |
| 128 | 202.61 / 155.08 | 202.95 / 155.46 | 70.51 / 67.11 | 10/10 |
| 512 | 607.50 / 558.74 | 608.06 / 559.32 | 68.10 / 70.90 | 10/10 |

The two pinned runs delivered 74.03 and 66.43 tokens/s at 128 tokens.
The cause of this variation is unresolved. Maximum sampled cgroup
[memory.current in launch order](service/sampled-mib.txt) was 19,762,
20,463, 20,447 and 20,447 MiB. Both profiles approached the 20 GiB cap.
Sampled scope swap was zero. Total scope memory includes reclaimable
file cache. Anonymous memory alone misses some driver allocations.
Only the native replay below measured the actual page-locked bytes.

## What changed

The [opt-in plan](plan.json) adds one field to the [input-cache plan](../input-cache/).
It allows the worker to use page-locked memory for all 3,920 host expert slots
at preload. This keeps the existing host grant of 19,340 MiB and device
grant of 14,848 MiB. The original nine shards, scales, routing, precision,
placement policy and slot counts remain unchanged. No expert is pruned.
The 6,615 MiB of page-locked memory cannot be reclaimed while in use.
Allow additional system memory for the OS and other applications. A failed
page allocation falls back to pageable storage. Keep pinning opt-in.

The [earlier partial trial](../host-pages/) covered 606 slots with a
different execution plan. These results apply only to the tested
combination of preloading, first-route placement, cached input tables
and the full pin budget. They do not isolate a change in transfer time.

## Native replay

The same executable ran pin1, base1, base2 and pin2 on the [90-request
schedule](../restore-counts/). A startup diagnostic confirmed 6,936,330,240
bytes pinned in each pin run and zero in each control. Every run streamed
1,080 full vocabulary rows with the same digest as the
[original control](../expert-retention/base.sha). The device pool peaked at
14,892,503,200 bytes in all four processes.

| Changing prompt | First step ms, base / pinned | Decode tokens/s, base / pinned | Faster first steps |
|---|---:|---:|---:|
| 16 | 60.45 / 37.00 | 69.74 / 71.67 | 10/10 |
| 128 | 200.43 / 150.29 | 67.46 / 70.12 | 10/10 |
| 512 | 601.87 / 552.35 | 64.84 / 67.26 | 10/10 |
| Development subset | 484.54 / 268.07 | single token | 48/48 |

The [paired summary](paired.json) also covers repeated prompts. The
development subset contains 24 questions run twice per configuration.
Native clocks exclude service transport.

## Reproduce

For this exact checkpoint, use the supplied plan with the mixed MoE build
script. Generate the same allocation in AxonMill by adding
`--pin-experts 3920` to the [input-cache options](../input-cache/#reproduction).
Other device grants and checkpoints may have different slot counts.

Run `bash check.sh` and `bash check-service.sh` here for offline verification.
On the tested RTX 5060 Ti with CUDA_HOME set, run
`bash replay.sh MODEL LAYOUT DEVELOPMENT.json` and `bash service.sh MODEL`.
Both use fresh processes and check the original files before and after.
Service runs use a single session, context 2,048 and 16 greedy tokens.
Each process runs in a 20 GiB memory scope with swap disabled.
