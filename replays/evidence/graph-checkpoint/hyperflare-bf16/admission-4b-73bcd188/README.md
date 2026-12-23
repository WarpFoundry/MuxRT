# Installed Qwen3.5-4B comparison · 24 December 2026

## Holdout

| Input tokens | Hyperflare TTFT (ms) | MuxRT TTFT (ms) | Hyperflare next 15 (ms) | MuxRT next 15 (ms) |
|---:|---:|---:|---:|---:|
| 16 | 44.76–44.93 | 23.54–24.19 | 311.91–312.19 | 271.53–271.85 |
| 128 | 45.56–45.77 | 28.21–28.84 | 312.07–312.12 | 271.91–273.29 |
| 512 | 84.51–85.30 | 82.51–83.47 | 312.61–312.73 | 274.76–275.40 |

All 24 latency checks passed. At 512 tokens MuxRT saved 1.17–2.52 ms
to first token and decoded 13.5–13.8% faster. In the second ONNX round
TTFT was 83.468 ms against Hyperflare's 84.639 ms. Both imports retained
all 200 Hyperflare positives and scored 201/384. Both lost question 531
against the original BF16 model.

## Development

| Input tokens | Hyperflare TTFT (ms) | MuxRT TTFT (ms) | Hyperflare next 15 (ms) | MuxRT next 15 (ms) |
|---:|---:|---:|---:|---:|
| 16 | 44.76–45.10 | 23.67–23.99 | 311.87–312.09 | 271.55–273.12 |
| 128 | 45.39–45.64 | 28.64–28.82 | 312.04–312.13 | 271.79–272.24 |
| 512 | 84.58–84.83 | 83.04–83.11 | 312.63–312.76 | 274.70–275.16 |

All 24 latency checks passed. MuxRT scored 190/384 against 189/384
for Hyperflare. MuxRT missed 11095 against Hyperflare and 2479 and
11059 against the original model. Hyperflare log probabilities changed
across processes on five development and nine holdout questions.
The policy remains ineligible for release.

## Installation and protocol

We ran the [alternating process protocol](../fresh-panels-5ea78f6a/)
on one RTX 5060 Ti 16 GiB. We ran the existing holdout first, then
development, using both question orders on each panel. This is a retest
of the same 384 + 384 questions. We used the same input IDs, BF16 weights
and KV, FP32 recurrent state, 1,024-token context and single greedy
session. Pruning, speculative decoding and prefix reuse were disabled.
Each range covers two imports and two rounds per import. Each median
uses eight requests after two warmups. TTFT includes service overhead.

- We used the [installed MuxRT 73bcd188 binaries](../installed-73bcd188/run4.json)
  for both imports. The [previous comparison](../activation-window-4b-4b41dad9/)
  used a different worker. See the [cache admission experiment](../replay-admission/)
  for the isolated MuxRT measurements.
- AxonMill de6a135 exported Torch Export and ONNX with graph rounding
  and mixer-matrix tails. Both checkpoint digests match the
  [installed artifacts](../installed-73bcd188/manifest4.json).
- Hyperflare 0.7.8 used the [rebuilt core procedure](../rebuilt-cores/)
  with an 11 GiB service budget. We verified all 33 weight shards.
  Each MuxRT process was followed by an independent Hyperflare process.

Run `bash recheck.sh` in this directory with Bash, jq and GNU coreutils.
Exit 1 reproduces a failed comparison. Exit 2 indicates invalid evidence.
The script checks host and worker hashes, weights, options, previous
MuxRT question rows and the two recorded verdicts. For the timing rows,
run `bash ../fresh-panels-5ea78f6a/timing.sh holdout 4` or replace
`holdout` with `questions`.
