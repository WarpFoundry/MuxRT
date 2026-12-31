# Long prefill mixer scheduling on RTX 5060 Ti

The experimental matrix worker uses one launch for the down and injection projections. Separate grid planes keep the three original accumulation chains. Their FP32 partials fit in the existing work buffer. The next step reduces them in order and produces the BF16 bottleneck. The expansion computes all four groups for each output and immediately merges them. This avoids writing and rereading an 8,192-wide FP32 intermediate.

The 128-row policy keeps its four-chain order. Smaller requests and decode keep their original dispatch. The checkpoint and stored scales are unchanged.

## Native measurements

The aligned prototype and the [previous worker](../sequence-schedule/) ran in trial, control, control, trial order. Each process handled 45 requests including warmups. Some CPU build activity overlapped the runs. First-step medians in milliseconds use five measured requests per length. These times include the native readout and differ from client TTFT.

| Tokens | Control 1 | Trial 1 | Control 2 | Trial 2 | Faster pairs |
|---:|---:|---:|---:|---:|---:|
| 16 | 38.05 | 38.06 | 39.21 | 38.70 | 6/10 |
| 128 | 132.42 | 132.83 | 136.05 | 133.86 | 5/10 |
| 512 | 303.92 | 270.73 | 306.32 | 271.67 | 10/10 |

The final implementation also handles partial groups of 64 rows. Run `bash extensions/mixed-moe/check-kv.sh` to compare injection gains, bottleneck and merged output against separate projections for all 49 eight-row multiples from 128 through 512.

The integrated worker measured 37.94, 133.13 and 270.90 ms on a separate native pass. All 225 native requests reproduced the archived IDs, winning logits and cache counters. With the [full vocabulary check](../sequence-schedule/development.sha256) all 384 development rows matched the previous worker at all 248,320 positions. The accuracy gate remains open with six misses against both Flare runs. No holdout prompts were used.

## Installed service

A fresh installed process reproduced all 720 IDs and token log probabilities of the previous service run. Run `bash check.sh` here to check the archived service results and the native comparisons. The [executable and descriptor hashes](binaries.sha256) identify the final worker and native stream. Each timing cell below is the median over five measured prompts.

| Input tokens | Device prefill ms | Client TTFT ms | Decode tokens/s |
|---:|---:|---:|---:|
| 16 | 37.53 | 37.88 | 76.47 |
| 128 | 132.06 | 132.50 | 73.52 |
| 512 | 279.87 | 280.53 | 71.29 |

The [historical Flare run](../gb206-replay/) recorded 276.13 ms for device prefill and 281.97 ms for client TTFT at 512 tokens. The trial took 3.73 ms longer on the device and 1.44 ms less at the client using the unrounded medians. There was no paired Flare measurement here. These results do not establish release parity.
