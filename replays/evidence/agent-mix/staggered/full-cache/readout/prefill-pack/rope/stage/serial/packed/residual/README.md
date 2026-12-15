# Skip rounding in the NVFP4 plan

The [deployed worker](../README.md) rounds the residual entering the
attention addition to BF16 and carries the resulting sum in FP32 to
the down-projection addition. Both RMS inputs use their immediate sum
before any skip-path store. Two private builds vary only the skip
boundary. The BF16 trial rounds the stored post-attention sum as well.
The FP32 trial removes the conversion before the attention addition.
These labels refer only to residual arithmetic. Both trials use the
same NVFP4 weights, scales, projections, activation packing and BF16 KV.
Neither variant is a matched-precision performance result.

Both panels have 32 short and 32 lookup cases. The original lookup
panel repeats 16 prompts twice. Misses count unique tasks solved by
at least one of the six frozen vLLM controls in that panel.

| Panel | Skip | Short | Lookup | Misses | Lost vs deployed |
|---|---|---:|---:|---:|---:|
| Original | Deployed | 24 | 4 | 4 | 0 |
| Original | BF16 | 22 | 10 | 7 | 3 |
| Original | FP32 | 22 | 6 | 6 | 3 |
| Independent | Deployed | 24 | 14 | 2 | 0 |
| Independent | BF16 | 27 | 8 | 9 | 7 |
| Independent | FP32 | 27 | 12 | 4 | 2 |

The FP32 trial recovered original lookup 5 but lost three short
answers there and two independent lookups. The BF16 trial did not
recover any of the six missing answers. Keep the deployed path.
The archived first-token margin check puts the expected first tokens
at ranks 2 through 8 for these six cases. Changing only tie ordering
cannot make those choices.

Use the default CLI at af622516 with the same CUDA build environment
as the parent replay. Run the following with a fresh work directory.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
for mode in bf16 fp32; do
    d="$work/$mode"
    python3 "$T/fp4_residual.py" "$CURRENT" "$d" "$mode"
    mkdir -p "$d/holdout"
    python3 "$T/prefill_slice.py" "$FP" "$d/bin/muxrt" "$d/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 --quality
    python3 "$T/prefill_slice.py" "$FP" "$d/bin/muxrt" "$d/holdout/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 --holdout
done
python3 "$T/check_readout_margin.py" "$FP"
python3 "$T/check_fp4_residual.py" "$FP"
```
