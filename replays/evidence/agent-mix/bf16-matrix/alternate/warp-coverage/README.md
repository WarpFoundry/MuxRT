# Warp coverage for partial BF16 projections

We compared dense CUDA workers from 1cf98abf and c148a467 with the
same release CLI from 77fe0213 and identical plugin descriptors.
The change affects the shared direct CUDA plan for 257–512 input rows
when M ≤ K and the last 64-row group contains 1–32 rows. It compares
two 32 × 128 tiles with different warp coverage against cuBLAS. No
extra timing slot, comparison buffer or model identifier is needed.
The previous 64 × 64 alternate is still used for full groups.

On a single RTX 5060 Ti (SM120, CUDA 13.0.88) we enabled the optional
CUTLASS and FlashInfer headers. [Independent matrix checks](matrices.txt)
covered nine projection shapes and three seeds. All 21,627 outputs
matched full-reduction cuBLAS bitwise with intact guard rows. The
fixture tests lengths 32–512, timing restart and eligibility boundaries.

## Service runs

The [existing short-input replay](../direct-tiles/README.md) ran with
fresh caches in ABBA then BAAB order, A old and B new. Each service
warmed one sweep of 33 requests, then ran four measured sweeps. Each
length uses three 512-token passages truncated to size, generating
one token per solo request. Original BF16 weights, full reductions,
no pruning, speculation or prefix reuse. The two series are checked
together for identical worker pairs, inputs, layouts, devices and output
IDs. Times are mean client milliseconds over 48 samples per build
and length. Positive percentages indicate a reduction from the old
time. Measurements from one worker start are correlated.

| Tokens | Qwen3-0.6B old / new | Reduction | SmolLM2-1.7B-Instruct old / new | Reduction |
|---:|---:|---:|---:|---:|
| 256 | 7.236 / 7.226 | 0.14% | 19.903 / 19.863 | 0.21% |
| 257 | 7.661 / 7.424 | 3.10% | 21.476 / 21.462 | 0.06% |
| 263 | 7.477 / 7.506 | −0.39% | 21.687 / 21.695 | −0.04% |
| 288 | 7.556 / 7.505 | 0.68% | 22.054 / 22.052 | 0.01% |
| 289 | 8.653 / 8.644 | 0.10% | 24.321 / 24.257 | 0.26% |
| 320 | 8.908 / 8.864 | 0.49% | 24.406 / 24.380 | 0.11% |
| 352 | 9.450 / 9.520 | −0.74% | 27.760 / 26.851 | 3.28% |
| 384 | 9.834 / 9.946 | −1.14% | 28.718 / 28.757 | −0.14% |
| 416 | 11.260 / 10.847 | 3.67% | 31.265 / 31.239 | 0.08% |
| 480 | 12.261 / 12.378 | −0.96% | 36.941 / 36.134 | 2.18% |
| 512 | 12.894 / 12.870 | 0.18% | 37.881 / 38.112 | −0.61% |

Total client time for the six affected lengths fell by 0.87% on Qwen3
and 1.09% on SmolLM2. The five control lengths took 0.06% and 0.10%
longer. Gains at 416 on Qwen3 and 352 and 480 on SmolLM2 repeated in
both series. Several lengths regressed, including 480 on Qwen3 in both
series. Qwen3 used row-cache-28 at a sampled peak of 2542 MiB and
SmolLM2 used no row cache at 4462 MiB across all starts. Every measured
first token matched across builds.

This comparison covers single-request prefill on resident weights.
It does not measure sustained decode, packed restoration, accuracy
on scored tasks or performance against other engines.

## Reproduction

Build both workers as in the [direct tile run](../direct-tiles/README.md#reproduction).
Use the same CLI binary for both installations. Run from the repo root
with OLD and NEW set to the two CLI paths and OUT to a new directory.

```bash
T=replays/benchmarks/native_stock
export MUXRT_CPU_PLACEMENT=pair
for pair in "SmolLM2-1.7B-Instruct 5328" "Qwen3-0.6B 2884"; do
  read -r name budget <<< "$pair"
  python "$T/short_tail.py" "$OLD" "$NEW" "$HOME/models/$name" "$OUT/runs" --budget "$budget"
done
for pair in "SmolLM2-1.7B-Instruct 5328" "Qwen3-0.6B 2884"; do
  read -r name budget <<< "$pair"
  python "$T/short_tail.py" "$NEW" "$OLD" "$HOME/models/$name" "$OUT/reverse" --budget "$budget"
done
```

To audit the archived files, use the following command. The combined
report uses the original A as the baseline for both series. The
individual replay command always treats its first executable as A.

```bash
PYTHONPATH=replays/benchmarks/native_stock python - <<'PY'
from short_tail import Path, check
root = Path("replays/evidence/agent-mix/bf16-matrix/alternate/warp-coverage")
for folder in sorted((root / "runs").iterdir()):
    check(folder, root / "reverse" / folder.name)
PY
```
