# Installed 0.8B comparison

The MuxRT d27ac834 runtime and the AxonMill ed26c93 wheel retained
all 109 answers required by 83 earlier captures. Both graph imports
answered 109 of 384 correctly. Hyperflare 0.7.8 answered 106. All 24
latency checks passed on the RTX 5060 Ti 16 GiB. Both runs sampled
1,648 MiB for MuxRT and 1,658 MiB for Hyperflare at 10 ms intervals.

**The strict check failed.** A new reference process for each import
with scheduler cost caching disabled still produced two different log
probabilities for identical choices. Both local scores repeated exactly.
The columns identify the MuxRT import paired with each reference run.

| Question | Peer token | Local log probability | Peer with PT2 | Peer with ONNX |
|---|---:|---:|---:|---:|
| 4896 | 32 | −1.516687 | −1.581703 | −1.523958 |
| 4832 | 35 | −1.641317 | −1.696009 | −1.641262 |

Each cell below spans four medians in milliseconds, two per import.
Each round used six warmup requests and eight timed requests per length.
The BF16 comparison used one session, greedy decoding, 1024 tokens of
context, no prefix reuse, no draft tokens and base residency.

| Tokens | MuxRT first | Hyperflare first | MuxRT next 15 | Hyperflare next 15 |
|---:|---:|---:|---:|---:|
| 16 | 4.81–5.19 | 9.80–10.10 | 55.34–55.52 | 62.48–62.62 |
| 128 | 6.16–6.55 | 10.09–10.47 | 55.67–55.84 | 62.44–62.71 |
| 512 | 15.92–16.57 | 16.88–17.44 | 56.95–56.98 | 62.68–62.81 |

Run `bash check.sh QUESTIONS` with the original panel to recompute
the [report](bundle/paired/report.json) and [verdict](bundle/verdict.json).
The final exit status is 1 for the failed gate. The [earlier installation](../isolated-starts/)
and [three-size replay](../../import-replay/) are separate experiments.
