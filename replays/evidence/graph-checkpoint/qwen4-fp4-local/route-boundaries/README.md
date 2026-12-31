# Expert placement and BF16 sums on GB206

The [scale isolation replay](guards.md) checks all four W4A16 fused functions at fixed placement.

Moving one job across a tile boundary by exchanging it with another job of the same expert can change the partition output. Restoring the layout restored every output bit. The same job swapped within its original tile gave identical results. This isolates a source of variation in the offline replay. It does not establish how many [live answer changes](../request-graphs/) it explains.

## Scope

The [earlier replay](../fused-order/) covered layer 0 and excluded out-of-partition jobs. Here each partition retains those jobs with local ID zero and coefficient zero. Active experts occupy consecutive slots in ascending order, following the [recipe remapping](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/components/tiered_moe_kernel/csrc/demand_and_wait.cu#L248-L291). The first 18 remap calls in each graph must match these partition bounds and have direct P8 mode disabled.

The fixture uses the pinned Flare 0.7.8 GB206 graph’s first pack, W4A16 and top-eight sum launches with private buffers and the weights of layers 0–8 from segment zero. Activations, expert IDs and coefficients come from MuxRT on the first 128 and 256 tokens of development prompt 212. This is a controlled operator replay. It neither reproduces a full Flare request nor modifies either service.

## Measurements

Each of six processes tested nine layers and two partitions per length. For each case, 16 fixed-layout repeats had bitwise identical outputs. Another 16 independent packs were compared with the initial layout. Sorting each new layout by route index within each expert also reproduced the canonical layout and both output tensors bit for bit.

| Rows | Repacks | Layout changed | Job output changed | Partition sum changed | Single swaps changing sums |
|---:|---:|---:|---:|---:|---:|
| 128 | 1,728 | 0 | 0 | 0 | No qualifying swaps |
| 256 | 1,728 | 1,728 | 308 | 236 | 179/308 |

Single swaps changed partition sums at zero-based layers 1, 3, 4, 5, 6 and 7 across the two batches. Layer 0 still had no sum changes.

For each repack that changed a job output, exchange the first changed job with the occupant of its alternate slot in the original layout. The selected job must reproduce the alternate output and all untouched jobs must keep their original bits. Repeat the swap layout, undo it and run the within-tile control. The swap denominator therefore includes only repacks with observed job changes. It cannot estimate the probability for a random pair.

## Reproduction

Run from this directory on the same GPU with CUDA_HOME set, a user systemd session, the verified local core and the frozen development inputs.

```sh
bash check.sh
bash replay.sh "$core" "$model" "$layout" "$development" > fresh.txt
bash check.sh fresh.txt
```

Each file records three processes in order. Columns are layer, rows, partition, changed layouts, cross-tile moves including masked jobs, runs with changed job outputs, runs with changed partition sums, changed job words, changed sum words, controlled swaps and swaps changing sums. Sum comparisons ignore the sign of zero. Counts vary with scheduling. The checker requires a stable 128-row control and at least one changed sum from a single swap per process.
