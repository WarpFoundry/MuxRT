# Smaller host backing for Qwen4 on RTX 5060 Ti

[AxonMill 32025c9](https://github.com/WarpFoundry/AxonMill/commit/32025c9)
can choose a minimum number of replaceable GPU slots. The original
[plan](../routed-batches/a16.json) reserves an entire top-8 decode pass
over 40 layers. The [alternative](compact-plan.json) reserves space for
64 assignments. Uniform layer quotas leave the remaining 13 slots in
the shared LRU. Only three allocation fields differ. Both deployments
used the [same executable](binaries.sha256), original weights, first-route
placement, W4A16 activations and 512-token prefill grants.

| Allocation | Original | Smaller host grant |
|---|---:|---:|
| GPU slots | 6,677 | 6,677 |
| Permanently resident experts per layer | 158 | 165 |
| Shared replaceable slots | 357 | 77 |
| Possible host images | 3,920 | 3,640 |
| Host grant, MiB | 7,383 | 6,911 |
| Device grant, MiB | 14,848 | 14,848 |

## Independent service processes

Each row gives median TTFT in ms and decode tokens/s over 15 subsequent
tokens. Each process ran five rounds with two warmups per length per
round. All 180 responses matched the archived control on all 2,880 IDs
and scores. Reported RSS includes the benchmark client and its descendants.

| Process in order | 16 | 128 | 512 | Peak sampled RSS, MiB |
|---|---:|---:|---:|---:|
| base1 | 183.83 / 57.84 | 720.30 / 56.97 | 2422.22 / 47.98 | 3859.50 |
| compact1 | 202.48 / 57.67 | 702.80 / 53.95 | 2396.55 / 47.08 | 3440.81 |
| compact2 | 172.83 / 60.12 | 702.22 / 57.43 | 2356.72 / 47.09 | 3440.80 |
| base2 | 174.67 / 59.83 | 713.58 / 55.72 | 2390.14 / 44.49 | 3877.07 |

All four sampled VRAM peaks were 14,274 MiB. Peak RSS fell by about
419 and 436 MiB in the two comparisons. Host images are created on demand.
The first observer started about 10 seconds into loading after a PID
handoff error. All four observers covered the measured requests. Peak
estimates exclude incomplete samples (4, 6, 1 and 3 respectively).
GPU UUIDs in client and observer logs were replaced with GPU-0.

## Separate CUPTI runs

Each trace covers one round. The following are counts of 1,769,472-byte
expert uploads within each timed device window. Each cell gives original
then compact. Prefill byte differences match the change in whole slots.

| Prompt | Prefill | Decode |
|---|---:|---:|
| 16 | 65 → 66 | 100 → 100 |
| 128 | 169 → 180 | 22 → 22 |
| 512 | 494 → 476 | 31 → 35 |

The compact plan suits a tighter host budget. Its smaller LRU can raise
traffic even with more permanently resident experts. Keep the original
default. The two longer TTFT medians improved in both comparisons, but
short prompts and decode had mixed results. These comparisons do not
establish speed or accuracy parity with Flare.

## Reproduction

Use a clean AxonMill checkout at the revision above for the offline step.

```sh
python3.12 -m axonmill.compilers.mixed_plan "$MODEL" "$PLAN" \
    --device-mib 14848 --host-mib 6911 --placement min-host --reserve-experts 64 \
    --fit-prompt 512 --kv-dtype float8_e4m3fn --moe-prefill bf16 --fixed-order first-route
```

Use MuxRT e3d17f43 for the [service procedure](../lookup-tiles/#reproduction)
with one deployment per plan. Use `bash extensions/mixed-moe/check-plan.sh PLUGINS MODEL`
for the native budget check. Follow the [observer and device instructions](../../../../benchmarks/decoder_panel/q4-speed/)
using the client PID for process sampling and 4096-byte markers for
device timing. Use [gaps.sh](../route-overlap/gaps.sh) on the raw worker
TSV to generate each gap table. Run `bash check.sh` here for archived
comparisons.

The [scored continuation replay](resume.json) matched uninterrupted
generation and the previous plan at 16, 128, 512, 513 and 1009 prompt
tokens. Run `check-resume.sh HOST DEPLOYMENT --scores` in the decoder
panel directory.

## Frozen questions

Run `questions/run-q4.sh HOST DEPLOYMENT PANEL` for both frozen panels.
The compact deployment matched every input sequence and all 768 previous
answer IDs. The saved pairs contain the question ID and output token ID.
Development scored 245/384 and holdout 248/384. This preserves the
[existing differences from Flare](../reference-repeat/). The checkpoint
passed the input manifest before and after testing.
