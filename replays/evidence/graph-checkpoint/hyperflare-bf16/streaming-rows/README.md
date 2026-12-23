# Single-row BF16 execution on SM120

This run compares the native worker at `702634b0` with the
[previous direct imports](../direct-2b-4b/) and their saved Hyperflare 0.7.8
reports. The host comes from MuxRT 0.2.0. The worker was built with the
default multi-architecture flags and cuBLAS headers using CUDA 13.0.88.
Both plugin directories use that [same worker](binaries.sha256).
The machine has one RTX 5060 Ti and driver 595.112.07.

The [projection policy](../../../../../extensions/hybrid-cuda/README.md#single-row-projection-policy)
changes the order in which weight reads are issued. It preserves the
accumulation order and reads the original BF16 matrices. The
[device tests](tiles.txt) include eligible shapes, partial rows and
unsupported widths. No extra weight cache was added.

## Method

Use the [sequential runner](../../../../../docs/benchmarks.md#check-both-sequential-runs)
with the rebuilt worker installed in both hybrid and gated-blocks directories.
Use [the same model files and settings](../direct-2b-4b/method.md).
Each engine runs separately, with one session, 1024 tokens of context,
greedy decoding and no speculative decoding, pruning or quantization.
Each timing round discards six warmups and uses eight trials per length.
Both rounds surround the forward and reverse passes over the same
384 questions. Only MuxRT was rerun. Small timing differences may
reflect changes in clocks and temperature.

The smaller [0.8B checkpoint](checkpoint0.8.sha256) uses the same client
and settings, with the model name and path changed. It checks output
regression against [both earlier export paths](../fused-release/run-4/paired/).
This is a direct import, so it cannot renew the paired export qualification.

## Results

Ranges span two round medians in milliseconds. First measures the first
token at the client. Decode measures the remaining 15 tokens.

| Model | Input | Previous first | Previous decode | New first | New decode | Peer first | Peer decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B | 16 | 10.93–11.13 | 142.72–142.91 | 10.75–10.8 | 140.52–140.58 | 20.34–20.66 | 143.19–143.29 |
| Qwen3.5-2B | 128 | 12.8–12.81 | 142.97–143.11 | 12.46–12.5 | 140.83–140.83 | 20.63–21.03 | 143.24–143.32 |
| Qwen3.5-2B | 512 | 36.79–36.98 | 143.77–143.78 | 36.67–36.82 | 141.79–141.87 | 36.96–37.04 | 143.43–143.43 |
| Qwen3.5-4B | 16 | 24.31–24.35 | 339.8–339.85 | 24.28–24.55 | 338.45–338.56 | 44.76–44.94 | 312.23–312.23 |
| Qwen3.5-4B | 128 | 31.01–31.12 | 340.08–340.24 | 31.12–31.16 | 338.92–338.92 | 45.48–45.72 | 312.38–312.45 |
| Qwen3.5-4B | 512 | 88.26–88.61 | 342.07–342.19 | 88.26–88.3 | 341–341.07 | 85.12–85.17 | 312.88–312.9 |

2B passed 12 of 12 timing comparisons, up from 10. The margin on the
512-token first response is small. A preliminary SM120-only build missed
one of those first-token comparisons. 4B passed 4 of 12. Its decode time
remains about 8–9% above the peer. Neither checkpoint passes the full gate.

The [offline screen](screen.json) from [AxonMill](https://github.com/WarpFoundry/AxonMill/blob/a35cbd6/docs/hybrid.md#compare-a-lossless-plan-across-checkpoints)
found no changed answer, log probability or generated ID on either
checkpoint. Both still miss the same required peer answers. 2B scored
131/384 and lost two. 4B scored 185/384 and lost four.

0.8B scored 109/384. Its direct run matched the earlier PT2 and ONNX
answer IDs and scores. All three checkpoints matched the corresponding
native controls on 960 generated positions each across the two rounds.
The same questions were used during earlier plan selection.

Run `bash recheck.sh` in this directory to verify captured outputs and
reproduce the failed matrix verdict. To score the two larger runs directly,
use `bash ../../../../benchmarks/decoder_panel/check-sequential.sh .`.
It should exit 1. A successful archive check does not grant release approval.
