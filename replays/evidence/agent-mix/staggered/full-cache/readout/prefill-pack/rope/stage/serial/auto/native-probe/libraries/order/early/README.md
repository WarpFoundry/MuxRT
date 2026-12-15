# In-place NVFP4 group order in the first five layers

The [observer](../README.md) found 30,235 of 30,319 rounded MLP
residual differences in layers 0–4. This private implementation uses
that range for every request on Qwen3-4B-NVFP4. The range was chosen
after seeing the panels. Treat both panels as diagnostic.

The upload phase reverses each row of 608 complete 16-channel groups of
the down weight and swaps the corresponding swizzled E4M3 scale bytes
in place. The original checkpoint stays unchanged. The gated activation
packer reads the same reverse order during SiLU and multiplication,
keeping the BF16 boundary and the existing E2M1 encoder. There is no
second product, comparison or extra resident weight copy. The measured
resident grant remains 5,589 MiB. Both prefill and pure decode consume
the reordered operands. The earlier observer changed only span
dispatches and covered all 36 layers, so these studies do not isolate
the effect of changing depth alone.

## Mixed quality

| Panel | Release | Early down | Lost | Gained |
|---|---:|---:|---|---|
| Original | 28/64 | 31/64 | add/1 | inventory 0 and 5 |
| Independent | 38/64 | 38/64 | lookups 0, 9 and 28 | add/3, add/5 and lookup 21 |

The original panel repeats each inventory prompt twice. Counts include
repeats. The early worker recovered inventory 5 but missed five other
items from the six-control union that the release already missed.
The four lost items above also fail retention. Keep the release worker.

## Single-request timing

A is math-preview and B is the private build using the same CLI. The
[serial protocol](../../../../../README.md) includes one warmup followed by
16 prompts in forward and reverse order. Each generates 64 tokens.
Both passes of each worker run against the same unpruned NVFP4 weights
and BF16 KV without speculation or prefix caching. The vLLM 0.35.0
control is archived. Phase boundaries include different host costs.
Pooled rates combine token counts and durations across both passes.

| Worker | Prompt tokens/s | Decode tokens/s | Client tokens/s |
|---|---:|---:|---:|
| vLLM archive | 15671.50 | 113.92 | 110.46 |
| A1 | 20646.95 | 125.67 | 122.39 |
| B1 | 20657.97 | 125.47 | 122.16 |
| B2 | 20647.95 | 125.50 | 122.17 |
| A2 | 20628.61 | 125.52 | 122.20 |
| Pooled A | 20637.77 | 125.59 | 122.29 |
| Pooled B | 20652.96 | 125.48 | 122.17 |

Both passes of A matched all 2,048 tokens per pass from vLLM.
Both passes of B differed on the same 24 of 32 sequences. Two
sequences diverged on the first token and 22 later. Outputs were
repeatable within each worker. Observed rate changes relative to A
were under 0.1% and the generated workloads differ. This experiment
does not establish a speed advantage over A.

## Reproduction

Use the parent CUDA 13 setup. BIN points to the extracted math-preview
CLI and FP to the public checkpoint directory. The standalone test
compares the full 2,560 by 9,728 packed weight and activation codes,
scales and padding against the parent permutation kernel. The activation
cases span 13 row counts and the five checkpoint global scales.

```sh
T=replays/benchmarks/native_stock
d=$(mktemp -d)
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -gencode arch=compute_120f,code=compute_120f \
    -DMUXRT_SM120_FP4 -DMUXRT_DENSE_CUBLAS -I"$MUXRT_CUBLAS_ROOT/include" \
    -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
    -Isrc/plugins/devices/cuda/native/include -Iextensions/dense-cuda \
    "$T/early_down.cu" -ldl -o "$d/compare"
python3 "$T/early_down.py" "$BIN" "$d/probe"
mkdir "$d/probe/holdout"
for arm in quality holdout; do
    out="$d/probe"
    if [ "$arm" = holdout ]; then out="$out/holdout"; fi
    python3 "$T/prefill_slice.py" "$FP" "$d/probe/bin/muxrt" "$out/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 "--$arm"
done
for arm in release1 probe1 probe2 release2; do
    mkdir "$d/$arm"
    cli="$BIN"
    case "$arm" in probe*) cli="$d/probe/bin/muxrt" ;; esac
    python3 "$T/prefill_slice.py" "$FP" "$cli" "$d/$arm/nvfp4-serial.json" --serial --slice-ms 0
done
"$d/compare"
python3 "$T/check_early_down.py" "$FP"
```

The last command checks archived measurements and exits nonzero on
changed serial tokens, missed throughput goals or lost answers.
