# Isolated W4A16 scale reads on GB206

All four fused functions produced the same BF16 job outputs and partition sums with adjacent and separated scale vectors. Both page-edge placements completed without an access error. Each comparison covered 264,536,064 job words (including masked routes) and 33,067,008 sum words. The [records](guards.txt) list layer, row count, partition, function ID, active expert count, job words and sum words.

| Rows | Function | Input and packing |
|---:|---:|---|
| 1 | 223 | First row of the 128-row input, direct remapped IDs |
| 128 | 439 | Frozen activation rows and graph pack |
| 256 | 316 | Frozen activation rows and graph pack |
| 512 | 67 | Two copies of the 256 rows, stable host grouping into 48-job tiles |

## What was compared

Each case uses one of the first nine layers and one half of its experts. The [placement replay](README.md) supplies the same frozen activations, routes and packed weights. Each input shape uses the first fused and sum kernels of its corresponding non-speculative graph. Packing is fixed within each comparison. Decode and 512 rows exercise the arithmetic on constructed inputs. They do not reproduce a live cache or its route placement.

1. Evaluate with the two 512-byte weight multiplier vectors in independent allocations. Check that active jobs are finite and nonempty, masked jobs are zero and rank-order FP32 addition rounded to BF16 reproduces the sum, allowing either sign of zero.
2. Rebuild the contiguous 2 KiB staging area in [gather destination order](../gb206-replay/operands.md). On disk both activation vectors precede both weight vectors. Read both unit activation vectors directly from the verified layer file. Use the same remapped weight multipliers as the control.
3. Bind arguments 10 and 15 to the same gate/up weight vector and 11 to the down weight vector. Place each vector at the beginning of its own read-only CUDA page, then at the end. The neighboring virtual pages have no access rights. Query all permissions before launching. Compare every BF16 output bit with the independent control in steps 2 and 3.

The page edges test negative and positive offsets in separate launches. They cover nearby accesses through the rebound weight pointers on the paths taken. They cannot rule out an unrelated alias in the live service or other branches. The [raw activation reciprocal check](../fused-scales/raw-scales.txt) still fails. This replay supplies no evidence for changing A16 arithmetic or source scales.

## Reproduce

Use the same prerequisites as the placement replay. The script verifies original inputs and deployment files before and after the experiment. Each of three runs must reproduce the archived coverage and pass every internal comparison.

```sh
bash replay.sh --guard-scales "$CORE" "$MODEL" "$LAYOUT" "$DEVELOPMENT" > fresh-guards.txt
bash check-guards.sh fresh-guards.txt
```
