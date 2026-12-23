# Tied vocabulary allocation on SM120

On 24 December 2026 we imported Qwen3.5 BF16 checkpoints directly with
the installed a61f45d6 runtime on one RTX 5060 Ti. Each deployment used
a 1,024-token context and one session. We replaced only the hybrid
worker, built from 2552a6c4 plus the allocation change in this commit.

| Size | Previous base MiB | New base MiB | Saved MiB | New default MiB |
|---|---:|---:|---:|---:|
| 0.8B | 1,648 | 1,520 | 128 | 2,258 |
| 2B | 3,792 | 3,568 | 224 | 5,554 |
| 4B | 8,338 | 8,018 | 320 | 13,172 |

[Memory samples](memory.tsv) give the largest worker process reading
from nvidia-smi every 25 ms and the number of observations. These are
sampled peaks, one run per cell. Startup time was not evaluated. The
additional checkpoint scan can make loading slower. The host still
budgets raw BF16 storage.

For each size, old and base both used base-budget.sh to disable optional
layer views. We compared the complete stream output for 30 greedy requests
(16 generated tokens each, with log probabilities) using cmp. Each pair
was identical. The SHA-256 digests identify those two streams. The full
row hashes the archived default-layout JSON instead. Its first 30 ID and
log probability arrays also matched the base stream.

The default run included 30 timing cases twice and 384 questions twice.
Run `bash recheck.sh` to compare outputs excluding timing with the previous
[worker](../warp-tiles/) and reproduce the sequential comparison against
[archived Hyperflare responses](../rebuilt-cores/) for 2B and 4B. There
was no new paired run. The script expects the quality gate to fail.

| Artifact | SHA-256 |
|---|---|
| Host | c0a7d98d4bc4bb8d341e0a9e8fab3cb4388bb7fb984f1d192b19f0a519164559 |
| Previous worker | ff82d3292a4bf773876d234260edea5f1c4c32f66a6725d7f3698093a2b81296 |
| New worker | 315b009e114d60ebf5ea79f324326e0de161d26484aee8dcbcf8d9bf9526843c |
