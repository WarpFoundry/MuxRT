# Checkpoint schedules with graph rounding

On 24 December 2026 we tested all 16 stage combinations with graph rounding
on the same RTX 5060 Ti 16 GiB as the [native rounding study](../stage-retention/).
The checkpoints, tokenizer, BF16 weights and KV, FP32 recurrent state,
1024-token context, single greedy session and 512-token prefill limit
were unchanged. We used no pruning, draft or prefix reuse. Hyperflare
0.7.8 was not rerun. This is a development set used for selection.

## Rejection screen

One forward pass covered the union of correct answers from the scalar
control and the [original](../direct-2b-4b/) and [rebuilt](../rebuilt-cores/)
peer captures. Each worker used a fixed policy for every input. The
[32 results](grid.jsonl) measure missed required answers only.

| Size | Required | No misses | Schedules screened |
|---|---:|---:|---:|
| 2B | 134 | 1 | 16 |
| 4B | 189 | 0 | 16 |

The 2B all-matrix setting advanced to paired testing. On 4B, using matrix
tails on Delta mixers and both GQA stages recovered question 11095 but
missed 7605, 7768 and 10802. The results do not support routing by question.

## Full 2B replay

Both graph imports scored 136/384 in each direction. They retained all
134 required answers and agreed on token IDs and log probabilities.
Compared with the earlier 136/384 feed-forward policy the new plan gained
11012 and lost 8403. Neither peer nor the scalar control got 8403 right.

| Import | First token at 512 (ms) | Next 15 (ms) | Checks passed |
|---|---:|---:|---:|
| Hyperflare rebuilt reference | 36.61–37.12 | 143.48–143.54 | — |
| Torch Export | 36.10–36.60 | 113.28–113.35 | 12/12 |
| ONNX | 36.16–36.88 | 113.32–113.37 | 12/12 |

The [round medians](pair2/summary.jsonl) are compared by round, length
and phase. The [restart check](pair2/repeat.json) covers MuxRT only.
Hyperflare log probabilities varied on 4896 in the original capture
and on 4896 and 4900 in the rebuilt capture. Qualification remains open.

## Reproduction

* Apply `patch -p1 < probe.patch` at MuxRT 78ecd4a1. Build the hybrid
  worker with CUDA 13, cuBLAS and MUXRT_HYBRID_ARCH=sm_120. Install it
  in a disposable a61f45d6 host archive, replacing both hybrid workers.
  Run `bash grid.sh HOST MODELS QUESTIONS HYPERFLARE_BF16_DIR NEW_OUTPUT`.
  The patch is for the screen only. Each file name gives the size,
  Delta setting and GQA setting. The matrix option covers both stages.
* For the 2B pair use AxonMill 126b86d hybrid-bundle --capacity 1024
  --paired --prefill-tail matrix --graph-rounding. Use MuxRT cbbaa6b3
  run-graph-sequential.sh with the same host archive and an unpatched
  78ecd4a1 worker. Each service runs two timing rounds around the forward
  and reverse question passes. Each length has two warmups and eight
  measurements per round. Compare the first token and next 15 separately.
* Run `bash recheck.sh` here for an offline replay. The uncompressed
  capture digests in the build report identify the two frontends.
