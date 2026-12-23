# Qwen3.5-0.8B paired replay with reverse checks

On 24 December 2026 both imports retained [all 109 required answers](retention.json)
and passed 24 latency checks. **Qualification failed** on the peer score
repeatability check. See the [paired report](paired/report.json).

| Import | Correct out of 384, MuxRT / Hyperflare | MuxRT device prefill at 512 (ms) | First token at 512 (ms), MuxRT / Hyperflare | Next 15 at 512 (ms), MuxRT / Hyperflare |
|---|---|---:|---|---|
| Torch Export | 109 / 106 | 15.04 | 15.91–16.02 / 16.77–17.04 | 56.85–56.88 / 62.72–62.76 |
| ONNX | 109 / 106 | 15.08 | 16.03–16.35 / 17.26–17.58 | 56.94–56.97 / 62.73–62.75 |

Each process ran two rounds at 16, 128 and 512 input tokens with two
warmups and eight measured requests per length. Sampled peaks were
1,648 MiB for MuxRT and 1,658 MiB for Hyperflare at 10 ms intervals.
Both engines repeated their choices in both directions. On question 4896
(585 tokens), the PT2 run's independent peer returned log probabilities
of −1.581703 and −1.523958 for token 32. Its ONNX counterpart returned
−1.523958 twice. MuxRT returned −1.516687 in all four passes. These
observations do not identify which prefill split the peer executed.

## Protocol

We used the a61f45d6 runtime archive and AxonMill cd93f5c hybrid-bundle
with --paired --capacity 1024. The [manifest](manifest.json) identifies
the exports. We ran run-paired.sh from b685224b with --base-only and
--fresh-peer against Hyperflare 0.7.8 on one RTX 5060 Ti 16 GiB.
Both used BF16 weights and KV, FP32 recurrent state, greedy decoding,
one session and no prefix reuse, pruning or speculation. The reference
verified weights at launch. Both processes restored four scheduler graph
costs. Separate XDG cache directories did not isolate the scheduler cache.
Hyperflare reads the user home directory and updated its cost file after
the first process. The two launches therefore shared persistent cost data.

Run `bash recheck.sh QUESTIONS_JSON` here to reproduce the failed verdict
and the retention result. The [89 earlier records](history.sha256) include
the 85 from installed-0efcfcf2 plus both imports from that installation
and checkpoint-budget. A peer answer in either direction counts.
Older single-pass records contribute their forward answers. Both local
passes must retain every required answer. This development panel has
been used in policy selection.
