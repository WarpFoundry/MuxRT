# BF16 comparisons on one GPU

The local reference is Hyperflare 0.7.8 on an RTX 5060 Ti with 16 GiB of
VRAM. Compare the same checkpoint, tokenizer, precision, pruning and decoding
settings. Count first-token latency and the next 15 tokens separately.
An extra correct answer cannot offset a lost reference answer.

| Checkpoint | Method | Latency checks passed | Answer retention |
|---|---|---:|---|
| [Qwen3.5-0.8B](../replays/evidence/graph-checkpoint/hyperflare-bf16/fused-release/) | Paired | 24/24 | All 109 required answers retained |
| [Qwen3.5-2B](../replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b/) | Sequential | 10/12 | 131 vs 130 correct, 2 reference answers lost |
| [Qwen3.5-4B](../replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b/) | Sequential | 4/12 | 185 vs 189 correct, 4 reference answers lost |

The 384 questions were used during plan selection. These results cannot
estimate accuracy on unseen data. The sequential runs used direct loading
to fit each engine separately on the GPU. At 512 input tokens, 2B trailed
by about 0.35 ms over 15 decode steps. On 4B the decode gap was about 9%
across all three lengths. See the [measurement index](../replays/README.md)
for configuration details and other workloads.
