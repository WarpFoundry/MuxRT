# Restart repeatability with the default scheduler cost cache

On 24 December 2026 we started three independent Hyperflare 0.7.8 processes
in sequence. Each reported four restored graph costs. All used the same
[executable, arguments and limits](peer.identity) across the three starts. We used the RTX 5060 Ti and
Qwen3.5-0.8B greedy BF16 deployment from the [policy study](../scheduler-policies/),
with default scheduling and disk persistence enabled. We used the
[pinned sequential client](../direct-2b-4b/prepare-client.sh) in peer mode.
Each process handled 30 timing prompts, 384 questions forward and reverse,
then the same 30 timing prompts. We did not reset the cache between runs.

| Process | Correct per pass | Score changes between passes | Question IDs |
|---|---:|---:|---|
| 1 | 106 | 3 | 4691, 4679, 4832 |
| 2 | 106 | 1 | 4896 |
| 3 | 106 | 0 | — |

The four affected prompts exceed 512 tokens. All choices and all 30 timing
sequences, including timing scores, repeated across starts. The archived
[MuxRT run](../tied-allocation/) retained every correct answer and scored
109. MuxRT was not retimed. The default cache did not guarantee stable
scores. This test does not isolate the cause of the variation.

## Historical comparisons

We also checked the [original](../direct-2b-4b/) and [rebuilt](../rebuilt-cores/)
captures. The table counts cases with at least one difference across both
directions and both builds. The deployments changed between builds, so
these data cannot isolate restart effects.

| Engine | Model | Changed choices / 384 | Changed scores / 384 | Changed timing sequences / 30 | Changed timing scores / 30 |
|---|---|---:|---:|---:|---:|
| MuxRT | 2B | 0 | 0 | 0 | 0 |
| Hyperflare | 2B | 11 | 383 | 6 | 30 |
| MuxRT | 4B | 0 | 0 | 0 | 0 |
| Hyperflare | 4B | 1 | 132 | 1 | 30 |

Run `bash recheck.sh` in this directory to verify both tables. Success
reproduces the observed differences. All earlier correct answers still
count toward retention.
