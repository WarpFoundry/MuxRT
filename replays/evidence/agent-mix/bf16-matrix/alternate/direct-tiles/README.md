# BF16 direct projection tile replay

The same native host (4426ccea) drove stock CUDA workers built with
CUTLASS and FlashInfer headers from 7636e6ac and b29ccf13. GPU was an
RTX 5060 Ti 16 GB, CUDA 13. Both used BF16 full reductions. The change
is in the shared short GEMM plan, with identical descriptors and no
model IDs in the decision. Only expanding projections with 257–512
tokens and 1–32 live rows in the last group of 64 change candidates.
The existing cuBLAS comparison and per-shape output checks still apply.

Each folder contains four fresh starts in old, new, new, old order.
Each start used an empty cache, warmed the 33-request schedule once,
then replayed it four times. Each request used one passage truncated
to the requested length, generating a single token. Columns give mean
client milliseconds, old then new, over 24 observations per build.
The five control lengths exercise the unchanged policy. Negative
reductions indicate longer times.

| Tokens | Qwen3-0.6B ms | Reduction | SmolLM2-1.7B-Instruct ms | Reduction |
|---:|---:|---:|---:|---:|
| 256 | 7.211 / 7.210 | 0.01% | 19.873 / 19.904 | −0.16% |
| 257 | 7.658 / 7.606 | 0.67% | 21.795 / 21.544 | 1.15% |
| 263 | 7.580 / 7.394 | 2.45% | 21.883 / 21.718 | 0.76% |
| 288 | 7.866 / 7.568 | 3.79% | 22.213 / 21.929 | 1.28% |
| 289 | 8.634 / 8.746 | −1.30% | 24.175 / 24.206 | −0.13% |
| 320 | 8.890 / 8.863 | 0.31% | 24.397 / 24.426 | −0.12% |
| 352 | 9.747 / 9.436 | 3.19% | 28.288 / 27.709 | 2.05% |
| 384 | 9.850 / 9.847 | 0.03% | 28.768 / 28.663 | 0.36% |
| 416 | 11.583 / 11.297 | 2.47% | 31.897 / 31.247 | 2.04% |
| 480 | 12.720 / 12.362 | 2.82% | 37.593 / 37.007 | 1.56% |
| 512 | 12.913 / 12.877 | 0.28% | 37.983 / 37.969 | 0.04% |

Total time fell 2.61% and 1.54% on affected lengths, respectively.
Controls changed by −0.09% and 0.02% using the same reduction metric.
Every first token matched across builds. Each run used resident storage
with the same sampled peak (2542 MiB with row-cache-28 for Qwen3 and
4462 MiB without a row cache for SmolLM2). This test has repeated
inputs and only two starts per build. It does not measure packed
restoration, decode, task accuracy or the SGLang and vLLM targets.

## Reproduction

Build each worker beside an identical release CLI using
`sh extensions/dense-cuda/build.sh "$root/plugins"` with the two header
roots configured. Set OLD and NEW to their CLI paths. For the independent
matrix check compile [bf16_short.cu](../../../../../benchmarks/native_stock/bf16_short.cu)
with the [CUDA fixture command](../../../bf16-kernels/short/README.md).
All 21,627 comparisons across nine projection shapes and three synthetic
seeds matched full-reduction cuBLAS, including intact guard rows.

```bash
T=replays/benchmarks/native_stock
export MUXRT_CPU_PLACEMENT=pair
python "$T/short_tail.py" "$OLD" "$NEW" "$HOME/models/SmolLM2-1.7B-Instruct" "$OUT" --budget 5328
python "$T/short_tail.py" "$OLD" "$NEW" "$HOME/models/Qwen3-0.6B" "$OUT" --budget 2884
```

To audit archived measurements from the repository root, use the model
directory as DIR and run the following command.

```bash
PYTHONPATH=replays/benchmarks/native_stock python -c 'import sys; from short_tail import check, Path; check(Path(sys.argv[1]))' "$DIR"
```
