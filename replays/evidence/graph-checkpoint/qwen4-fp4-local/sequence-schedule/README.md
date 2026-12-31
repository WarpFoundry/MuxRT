# Scheduling long causal spans on RTX 5060 Ti

The optional matrix worker separates Q/K normalization and decay preparation from the serial state update. Independent warps now advance 32 value columns each. They keep key channels in order and reuse the convolution workspace. Full attention shares the online softmax factors among four output channels per thread. Both paths use the existing implementation below 32 rows. Decode, the checkpoint and its precision are unchanged.

Run `bash extensions/mixed-moe/check-kv.sh` from the repository root for serial comparisons of the BF16 outputs, FP32 recurrence and both KV representations. For the frozen panel use `bash extensions/mixed-moe/check-matrix.sh --full-scores MODEL LAYOUT DEVELOPMENT.json` on the original CUDA 13 machine. Run `bash check.sh` here to check the archived request comparisons without a GPU.

## Native first step

The [32-job control](../matrix-worker/) at d8408a5c and the trial used identical pinned plans. Run order was trial, control, control, trial. Each fresh process handled 45 requests including warmups. The 180 responses matched the same reference IDs, winning logits and cache counts. Some CPU compilation overlapped the runs. These are engineering measurements, with no simultaneous Flare run.

| Input tokens | Control 1 ms | Trial 1 ms | Control 2 ms | Trial 2 ms | Faster pairs |
|---:|---:|---:|---:|---:|---:|
| 16 | 38.29 | 37.92 | 38.72 | 38.71 | 7/10 |
| 128 | 137.06 | 132.77 | 138.52 | 134.80 | 10/10 |
| 512 | 322.27 | 303.70 | 324.57 | 305.77 | 10/10 |

Each cell is a median over five measured requests. Decode rates varied in both directions.

## Development scores

The native control and trial each emitted 384 rows of 248,320 finite FP32 logits using `--raw-logits`. Both 381,419,520-byte streams had the same [SHA-256 digest](development.sha256). Their winners and winning scores agreed with the [routed activation replay](../routed-activation/) on every row. The trial still answered 249 questions correctly and missed six that Flare answered correctly twice. The holdout was excluded.

## Installed worker

A fresh service process handled 45 requests. All 720 generated IDs and token log probabilities matched the archived 32-job service run. The host, descriptor and q4-speed client were identical. Each cell uses five measured samples.

| Input tokens | Device prefill ms | Client TTFT ms | Decode tokens/s |
|---:|---:|---:|---:|
| 16 | 37.64 | 38.00 | 69.48 |
| 128 | 132.72 | 133.17 | 73.61 |
| 512 | 304.07 | 304.67 | 71.40 |

Compared with the previous service run, 512-token TTFT fell from 321.31 to 304.67 ms. At 16 tokens decode fell from 74.02 to 69.48 tokens/s. That shape does not use the new kernels and the native trials did not show a consistent decode change. The [historical Flare measurements](../gb206-replay/) were 276.13 ms for device prefill and 281.97 ms for TTFT at 512 tokens. Both gaps remain open. This is not a paired release comparison.
