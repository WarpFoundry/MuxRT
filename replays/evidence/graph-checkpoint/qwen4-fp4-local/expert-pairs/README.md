# Sharing activations between two expert output channels

**Keep the single-channel implementation.** An RTX 5060 Ti trace showed
less GPU work, but repeated service measurements did not establish a
client benefit. The candidate is archived as a patch against e1f97244.

## Client measurements

The same A16 plan and original Qwen4 FP4 shards were used in eight fresh
processes. Order was base1, pair1, pair2, base2, pair3, base3, base4, pair4.
Each process completed five rounds with two warmups per length and one
timed request per length. The medians below pool 20 timed requests per
length per build. All 360 requests including warmups matched saved token
IDs and scores.

| Input | TTFT ms, base / pair | Decode tokens/s, base / pair | Faster TTFT samples | Median paired TTFT difference (ms) |
|---|---:|---:|---:|---:|
| 16 | 113.05 / 205.94 | 58.16 / 54.93 | 10/20 | +1.32 |
| 128 | 380.89 / 407.91 | 59.43 / 52.72 | 10/20 | +0.45 |
| 512 | 1,127.07 / 1,291.80 | 60.02 / 47.00 | 11/20 | −24.28 |

[Paired differences](paired.json) match process suffix, round and input.
The median of those differences can differ substantially from the
difference of pooled medians. At 512 tokens the candidate improved
the first process comparison but regressed in the remaining three.
Decode slowed even though the single-token path was unchanged.
System load was uncontrolled and no measurements were dropped.

## Separate GPU captures

In the grouped projection each warp shares every input vector between
two adjacent channels. Each lane keeps independent FP32 accumulators.
The low lane bit selects the channel and the next two bits select the
job. The original 4, 2, 1 reduction order is retained. The table gives
one CUPTI measurement per build, base first. Expert totals include
grouped_wave, project_wave and swiglu including shared activations.

| Input | Expert subtotal ms, base / pair | All kernel ms, base / pair | Traced prefill span ms, base / pair |
|---|---:|---:|---:|
| 16 | 24.02 / 21.47 | 45.98 / 43.41 | 119.17 / 116.96 |
| 128 | 116.00 / 106.40 | 234.61 / 225.05 | 381.35 / 369.24 |
| 512 | 425.28 / 397.92 | 923.96 / 896.21 | 1,219.88 / 1,156.88 |

## Reproduction

Apply the decompressed patch with git apply in a separate checkout.
Use the [readout reuse procedure](../readout-reuse/) for builds, timings,
trace aggregation and native checks. Both question panels and the
scored continuation test ran after base2. All 768 answers matched the
previous implementation, including its [independent misses](../gb206-replay/).
No new Flare comparison was performed.

For the [full vocabulary check](../grant-order/#comparing-native-implementations)
use the same requests generator, replacing its jq filter with
`select(.step==127)|.step=512`. The resulting 29 prompts span 78 to
418 tokens. Use the same deployed descriptor and step size in both
arms. The harness compared all 14,402,560 FP32 values byte for byte,
including non-winning tokens. [Digests](logits.json) identify the
input and output. The temporary vectors were removed.

Run `bash check.sh` here to verify the archived token outputs, regenerate
the client medians and paired statistics and check trace totals. Repeating
the full vocabulary comparison requires the original model and GPU.
