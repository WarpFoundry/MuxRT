# One resident process and paired requests on the same checkpoints

On 24 December 2026 we ran Qwen3.5-0.8B on an RTX 5060 Ti 16 GiB.
We tested two ways of comparing MuxRT and Hyperflare 0.7.8. Each used
its own client for both engines. We kept the checkpoints, executable
digests and greedy settings fixed across protocols. Both independent
reference launches per protocol verified their weights and disabled
the persistent scheduler cost cache. The engine still schedules work
during each session.

* [Process alternation](live/comparison.json) ran a whole panel on
  MuxRT PT2, the reference, MuxRT ONNX and the reference again.
  This exercises the one-resident path for GPUs where both models
  cannot fit. It does not establish large-model performance.
* [Request alternation](paired/report.json) ran both engines together
  and switched which engine went first on successive requests. Each
  graph import had its own new reference process. We sampled memory
  in separate timing passes every 10 ms.

Every process completed two timing rounds around the unchanged 384
development questions in forward and reverse order. For each input
length (16, 128, 512), each timing round includes two warmups and
eight measured requests producing 16 tokens. The first-token times
include service overhead. Decode times cover the next 15 tokens.
Ranges below span the two medians per import across both imports.

| Protocol at 512 | MuxRT first (ms) | Hyperflare first (ms) | MuxRT decode (ms) | Hyperflare decode (ms) | Checks passed |
|---|---:|---:|---:|---:|---:|
| Process | 15.76–16.52 | 16.48–17.18 | 50.02–50.17 | 62.65–62.76 | 24/24 |
| Request | 15.91–16.33 | 16.79–17.63 | 50.13–50.30 | 62.74–62.79 | 24/24 |

Checks compare corresponding rounds across all three lengths. In the
request run, device prefill medians at 512 were 15.127 and 15.134 ms
for MuxRT. Sampled memory was 2,256 MiB for MuxRT and 1,658 MiB for
Hyperflare. The [earlier base configuration](../paired-reverse/) used a
different worker, so the results cannot isolate the effect of layer views.

**Both protocols failed score repeatability.** All four MuxRT captures
agreed on answers and log probabilities. They scored 109/384 compared
with 106/384 on the peer. The [91-file history check](retention.json)
retained every required answer. In both protocols, the first reference
process changed the score on 4896 and the second on 4896 and 4832.
Choices stayed fixed. Neither sharing the GPU nor persisting scheduler
costs is necessary for this variation.

## Reproduction

Use the a61f45d6 host archive with both hybrid workers replaced by
a default sm_120 CUDA 13 build from e3a6f4a9 with cuBLAS. The original
archive worker rejected the new explicit per-block schedule before
measurement. The measured installation is a development build.
Use AxonMill cd93f5c hybrid-bundle --paired --capacity 1024 --prefill-tail
scalar. Compare the [manifest](live/build.json) and [binaries](live/tools.sha256).
The weight audit matched 1,504,791,232 bytes. The reference used a BF16
recipe with BF16 KV and FP32 recurrent state. Both engines used a
1,024-token context and single session, without pruning, speculation or
prefix reuse. MuxRT used its default layer views.

Use the [process and request runners](../../../../benchmarks/decoder_panel/)
at fb6c7f62 with --fresh-peer. Supply the same verified launcher for
both and the greedy source file for the paired run. To verify the
recorded results offline, run `bash recheck.sh QUESTIONS_JSON`.
Successful replay verifies the stored results, including failed checks.
