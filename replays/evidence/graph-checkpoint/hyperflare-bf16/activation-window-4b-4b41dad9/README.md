# Qwen3.5-4B vs Hyperflare · 24 December 2026

**Holdout result · 23/24 latency checks passed.** At 512 input tokens the
second ONNX round took 84.708 ms to first token against 84.537 ms for
Hyperflare. All four matched decode medians were faster by 13.8–14.1%.
Both MuxRT imports scored 201/384 and Hyperflare scored 200/384.
MuxRT retained all current Hyperflare positives but lost question 531
against the original BF16 model. The policy remains ineligible.

| Input tokens | Hyperflare TTFT (ms) | MuxRT TTFT (ms) | Hyperflare next 15 (ms) | MuxRT next 15 (ms) |
|---:|---:|---:|---:|---:|
| 16 | 44.67–45.01 | 23.45–24.24 | 312.38–312.41 | 271.50–272.37 |
| 128 | 45.40–45.81 | 28.18–28.80 | 312.50–312.70 | 271.97–272.18 |
| 512 | 84.54–85.48 | 82.56–84.71 | 312.93–313.05 | 274.41–274.99 |

On development MuxRT passed 24/24 latency checks and scored 190/384
against 189/384. It lost 11095 against Hyperflare and 2479 and 11059
against the original model. Hyperflare log probabilities changed on
four development and nine holdout questions across processes.

## Installation and protocol

We ran the [alternating process protocol](../fresh-panels-5ea78f6a/)
on one RTX 5060 Ti 16 GiB. We ran the existing holdout first, then
development, using both question orders on each panel. This is a retest
of the same 384 + 384 questions. We used the same input IDs, BF16 weights
and KV, FP32 recurrent state, 1,024-token context and single greedy
session. Pruning, speculative decoding and prefix reuse were disabled.
Each range covers two imports and two rounds per import. Each median
uses eight requests after two warmups. TTFT includes service overhead.

- MuxRT 0.2.0 host from a61f45d6 (runtime archive SHA-256
  `39994bddcba3526d235b4f62829303f99fa7767be201be103674f3d0e9ed2d11`).
  Its executable matches the [installed host](../installed-0efcfcf2/bundle/installed.sha256).
  We used the [production CUDA worker](../activation-window/workers.sha256)
  from 4b41dad9. See the [within-process comparison](../activation-window/)
  for the effect of changing the cache window in isolation.
- AxonMill 02ae0a1 exported Torch Export and ONNX with graph rounding
  and mixer-matrix tails. Both produced the same checkpoint hashes as
  the [prior run](../fresh-panels-5ea78f6a/4/).
- Hyperflare 0.7.8 used the [rebuilt core procedure](../rebuilt-cores/)
  with an 11 GiB service budget. We verified all 33 weight shards.
  Each MuxRT process was followed by an independent Hyperflare process.

Run `bash recheck.sh` in this directory with Bash, jq and GNU coreutils.
Exit 1 reproduces a failed comparison. Exit 2 indicates invalid evidence.
The script checks host and worker hashes, weights, options, previous
MuxRT question rows and the two recorded verdicts. For the timing rows,
run `bash ../fresh-panels-5ea78f6a/timing.sh holdout 4` or replace
`holdout` with `questions`.
