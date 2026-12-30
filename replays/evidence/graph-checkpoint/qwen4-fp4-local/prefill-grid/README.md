# Qwen4 FP4 prefill launch batching

This measures MuxRT against itself on the RTX 5060 Ti. The original nine
shards, A16 execution plan, prompt IDs and greedy sampling stayed fixed.
The [independent Flare replay](../gb206-replay/) remains a separate
diagnostic. Neither the scale discrepancy nor the missing answers are
resolved by this change.

| Input tokens | Old TTFT (ms) | Batched TTFT (ms) | Old / batched decode (tokens/s) | Old / batched prefill launches |
|---:|---:|---:|---:|---:|
| 16 | 143.72 | 128.34 | 47.00 / 58.88 | 3,074 / 2,116 |
| 128 | 557.46 | 431.41 | 50.99 / 61.53 | 17,422 / 3,052 |
| 512 | 1,686.65 | 1,343.34 | 54.22 / 58.57 | 69,022 / 11,542 |

The old worker is ee5ccf80 (`base`). The intermediate worker (`grid`)
batches attention, input mixing and lookup. The final worker f3be9b32
(`wide`) also batches the shared expert before routed dispatch.
Independent blocks still process eight rows each. A launch covers up to
128 rows using the routed output buffer before its first write. Short
tails use the original smaller projections. The expert ranks and
per-token reduction order are unchanged.

Each service file contains five rounds with two warmups per input length
per round, one measured request per length and 16 output tokens.
The table pools ten measured values per length and worker. Run order was
base1, grid1, grid2, base2, wide1, wide2. The intermediate worker lost to
the control in the second pair. The final two runs came last, so timing
drift can affect the comparison, especially decode. The decode path did
not receive a dedicated optimization. Separate CUPTI runs count launches
on the first measured sample of each length. At 512 tokens summed kernel
time fell from 1,410.1 to 1,163.4 ms. This sum excludes transfer and idle
time and is distinct from client TTFT.

Run `bash check.sh` here to recompute timing summaries, check kernel totals
and compare greedy IDs and log probabilities with the archived control.
The final worker also reproduced the scored resume samples and all 768
single-token answers (245/384 development, 248/384 holdout). The source
manifest passed before the final worker evaluation and again after both
question sets. Worker and plan hashes are in [binaries.sha256](binaries.sha256).
