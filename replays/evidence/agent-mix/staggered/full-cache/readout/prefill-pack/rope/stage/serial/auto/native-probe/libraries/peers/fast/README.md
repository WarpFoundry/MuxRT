# Reusing BF16 down and gate weights on RTX 5060 Ti

These private workers extend the [shared-weight worker](../README.md).
The down projection has 9,728 inputs per output. Its earlier 16-lane
replay disagreed with single-row cuBLAS. Here each warp processes one
output row, keeps separate FP32 sums for the two requests and folds
lanes at distances 16, 8, 4, 2 and 1. This removes a second read of the
weight matrix. The cached variant also shares the existing gate/up
cache and its exceptional tile handling between requests. Each request
retains the accumulation and shuffle order of the one-row gate kernel.
QKV and attention output retain the parent shared kernels.

The standalone CUDA test uses 128 seeded input pairs per projection
and one synthetic weight matrix per shape. All 655,360 down outputs
matched the corresponding full-reduction cuBLAS single-row calls. All
4,980,736 gate/up outputs matched the cached single-row kernel. These
are observed comparisons for this GPU and library version. CUDA events
cover 100 consecutive launches after eight warmups per method. The
same buffers are reused. Times are microseconds per pair.

| Projection | Release | Previous shared | New paired kernel |
|---|---:|---:|---:|
| Down | 124.816 | 244.972 | 134.123 |
| Gate/up | 195.133 | 244.419 | 201.441 |

## Live service

The parent paired fixture uses the same 16 prompts once in each
arrival role. The comparison covers all 2,048 generated tokens against
both the solo release and its archived solo vLLM control. Intervals
are medians between consecutive shared decode completions. All rows
use the same BF16 checkpoint, full reductions and 11,160 MiB grant.
The first two rows use the archived parent measurements. Each variant
ran once. Small differences need repeated measurements.

| Default scheduling | Median interval (ms) | Different sequences / 32 |
|---|---:|---:|
| Release | 19.066 | 11 |
| Previous shared | 25.090 | 0 |
| Shared with 32-lane down | 21.028 | 0 |
| Also share cached gate/up | 19.208 | 0 |

The cached worker cut the interval by 23.44% relative to the previous
shared implementation. It took 0.74% longer than the release on this
run. Under mixed scheduling, 26 shared prefill and 825 shared decode
steps gave a 19.233 ms median paired decode interval. The 32-token
prompt diverged at generated index 14 when the peer's prefill joined.
The new pure-decode kernels do not run on that span dispatch.

## Mixed quality and timing

In the [mixed quality panels](../../../../README.md), the cached
worker and archived BF16 full-reduction vLLM 0.35.0 control each
scored 54/64 on both panels. All answers matched through the first
stop. On the original panel 49 streams matched in full and 15 differed
only after a shared stop. On the independent panel those counts were
48 and 16. No release answer was lost. Independent lookup/9 remains
a loss relative to the earlier 55/64 MuxRT worker.

On the separate five-pair timing fixture the cached worker served
5,204.83 incoming prompt tokens/s and 47.90 ongoing decode tokens/s
versus 4,654.39 and 42.19 in the archived vLLM control. All timing
tokens matched. This comparison includes different host costs at
phase boundaries. The single peer divergence and historical lookup
regression keep the combined mixed check open. No release change.

## Reproduction

Use the parent CUDA 13 setup and the same math-preview CLI in BIN.
The first checker verifies default scheduling, matching all solo tokens
and improving on the earlier shared implementation. The second audits
the mixed runs, including both arrival roles,
and exits nonzero if any serial outputs change, required answers are
lost or the mixed timing comparison fails.

```bash
T=replays/benchmarks/native_stock
d=$(mktemp -d)
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_120f --default-stream per-thread \
  -Isrc/plugins/devices/cuda/native/include -I"$MUXRT_CUBLAS_ROOT/include" \
  "$T/peer_fast.cu" -ldl -o "$d/check"
python3 "$T/peer_fast.py" "$BIN" "$d/down"
python3 "$T/peer_fast.py" "$BIN" "$d/cached" --cached
for key in down cached; do
    python3 "$T/prefill_slice.py" "$BF" "$d/$key/bin/muxrt" "$d/bf16-$key.json" --peers --slice-ms 0
done
"$d/check"
mkdir -p "$d/mixed/holdout"
for arm in peers quality holdout timing; do
    flags=(--mixed --staggered --slice-ms 0)
    out="$d/mixed/bf16-quality-final.json"
    case "$arm" in
        peers) flags+=(--peers); out="$d/mixed/bf16-cached.json" ;;
        quality) flags+=(--quality) ;;
        holdout) flags+=(--holdout); out="$d/mixed/holdout/bf16-quality-final.json" ;;
        timing) out="$d/mixed/bf16-timing-final.json" ;;
    esac
    python3 "$T/prefill_slice.py" "$BF" "$d/cached/bin/muxrt" "$out" "${flags[@]}"
done
python3 "$T/check_peer_fast.py" "$BF"
python3 "$T/check_fast_mixed.py" "$BF"
```
