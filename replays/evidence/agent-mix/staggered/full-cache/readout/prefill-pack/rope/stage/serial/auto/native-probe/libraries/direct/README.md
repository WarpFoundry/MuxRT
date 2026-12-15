# E2M1 rounding on Qwen3-4B-NVFP4

The [release](../README.md) and the vLLM quantizer agree on the
[packing probes](../../../../../../../midpoints/README.md). Here we
compare that shared convention with exact rounding for a fixed E4M3
block scale. All experiments use the RTX 5060 Ti and the same NVFP4
checkpoint. No production kernel changed.

## Reachable values

For each of the 125 distinct input global scales we enumerate every
nonnegative finite BF16 peak and apply the production E4M3 conversion.
For each reachable positive E4M3 scale we can pair the largest peak
that maps to it with any BF16 magnitude up to that peak in the same
16-value block. We count each such pair once per global scale. A
separate NumPy check reconstructs scale boundaries including even ties.
Zero-scale blocks always encode zero magnitude.

For each pair we compare the magnitude times the global scale with
the seven E2M1 midpoints times the block scale in FP64. These products
are exact. Equality selects the even code. This tests rounding after
the choice of scale. It excludes signs, NaNs and infinities.

| Global scale | Reachable pairs | Release differences | Direct division differences |
|---|---:|---:|---:|
| 64 | 2,024,500 | 42 | 0 |
| 224 | 1,995,556 | 88 | 0 |
| All 125 | 250,918,251 | 130 | 0 |

The checkpoint uses 64 at layer 24 down and 224 at layer 8 gate/up
(zero-based). The release multiplies by two nested approximate
reciprocals. The experimental worker multiplies each BF16 value by the
global scale then divides by the block scale with FP32 round-to-nearest.
Both paths encode the same lanes before the direct result is stored.

## Live generation

The counters include the warmup pair and both prefill and decode.
They count changed nibbles on the experimental trajectory. The
[paired protocol](../README.md) excludes warmup from grading.

| Panel | Changes at 64 | Changes at 224 | Other | Release correct | Direct correct |
|---|---:|---:|---:|---:|---:|
| Original | 161254 | 138098 | 0 | 28/64 | 29/64 |
| Independent | 136854 | 120142 | 0 | 38/64 | 37/64 |

Both workers scored 66/128. Direct division recovered none of the six
answers missing from the release against the union of controls. It also
lost original lookup 20 and independent lookups 9, 16, 20 and 23.
Keep the production reciprocal order. The two sites changed together,
so the counters cannot attribute any individual answer to one layer.

## Replay

Use the parent CUDA 13 and Python environments. BIN is the extracted
math-preview CLI. FP is the local checkpoint. Run from the repo root.

```sh
T=replays/benchmarks/native_stock
d=$(mktemp -d)
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_120f -Isrc/plugins/devices/cuda/native/include -I"$MUXRT_CUBLAS_ROOT/include" "$T/direct_pack.cu" -ldl -o "$d/audit"
python3 "$T/check_direct_pack.py" | "$d/audit" > "$d/cases.jsonl"
python3 "$T/direct_pack.py" "$BIN" "$d/direct"
mkdir "$d/direct/holdout"
for arm in quality holdout; do
    out="$d/direct"
    if [ "$arm" = holdout ]; then out="$out/holdout"; fi
    MUXRT_PACK_COUNTS="$out/counts.json" python3 "$T/prefill_slice.py" "$FP" "$d/direct/bin/muxrt" "$out/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 "--$arm"
done
python3 "$T/check_direct_pack.py" "$FP"
```

The last command audits archived results and exits nonzero on retention failure.

## Isolating the two projections

Two additional private builds each apply the direct result to just
one global scale. The checker reads the safetensors header and the
actual FP32 tensors, compares all 252 values to the archived table
and requires that only the expected projections carry 224 or 64.
Both workers still count all potential differences on their own
trajectory before deciding which result to store. Only the enabled
site changes. Prefill and decode share the same decision.

Each panel has 64 requests. The first difference from the release is
classified as first token, later through the first stop, or after a
shared stop. A difference only after a shared stop cannot change the
grade. The harness generates all 64 tokens regardless of stops.

| Panel | Direct sites | Correct | First | Later | After stop only | Identical |
|---|---|---:|---:|---:|---:|---:|
| Original | Gate/up | 29 | 24 | 9 | 31 | 0 |
| Original | Down | 28 | 3 | 1 | 50 | 10 |
| Original | Both | 29 | 20 | 13 | 30 | 1 |
| Independent | Gate/up | 38 | 16 | 9 | 39 | 0 |
| Independent | Down | 38 | 4 | 1 | 49 | 10 |
| Independent | Both | 37 | 16 | 10 | 37 | 1 |

Either single change recovered add/6, while applying both reverted
that gain. Gate/up alone lost original lookup 20, add/4 and independent
lookups 9, 16, 20 and 23. Down alone lost sort/2 and independent lookup
20. All four arms missed original inventory 5, 25 and 35 and independent
lookups 2 and 27. This rules out these four fixed rounding policies
as a solution to the retention failures. The results do not establish
a general ranking of the layers across checkpoints.

For reproduction, use the same environment as above and a new scratch
folder. Only the experimental workers receive the site selection.
The checker prints a four-bit grade per changed item in release,
gate/up, down, both order. It keeps repeated requests separate before
displaying the distinct IDs. It exits nonzero if either candidate
misses a release success or a success of any vLLM control.

```sh
d=$(mktemp -d)
for site in gate down; do
    python3 "$T/direct_pack.py" "$BIN" "$d/$site" --site "$site"
    mkdir "$d/$site/holdout"
    for arm in quality holdout; do
        out="$d/$site"
        if [ "$arm" = holdout ]; then out="$out/holdout"; fi
        MUXRT_PACK_COUNTS="$out/counts.json" python3 "$T/prefill_slice.py" "$FP" "$d/$site/bin/muxrt" "$out/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 "--$arm"
    done
done
python3 "$T/check_pack_sites.py" "$FP"
```
