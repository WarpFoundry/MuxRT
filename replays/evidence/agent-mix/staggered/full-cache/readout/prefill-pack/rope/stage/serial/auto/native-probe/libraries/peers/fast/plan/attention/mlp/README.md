# Paired arrivals with stock vLLM 0.35.0 on the RTX 5060 Ti

Each engine received the same 16 pairs of Qwen3-4B prompts in the
same order with 250 ms between arrivals, after one warm-up pair. Each
request generated 64 greedy tokens ignoring EOS. The checker verifies
that every second request arrived during the first request's decode.
It checks the GPU, file hashes, token schedule, BF16 reductions, cache
settings and engine controls against the solo runs. No pruning,
speculative decoding or prefix caching was added. MuxRT uses the
[57d90f7e worker](../native/README.md) with mixed scheduling. vLLM
uses its default scheduler. The policy determines which rows execute
together on each device step.

Incoming rate divides total second-prompt tokens by summed time from
acceptance to first token. Ongoing rate divides 16 times 63 tokens
by summed first-request decode duration from first to last token.
MuxRT uses worker dispatch timestamps. vLLM uses the async generator
timestamps, which include delivery overhead. These single runs are
service measurements with different host boundaries. They do not
isolate GPU kernel speed or variability across process launches.

| Precision | Engine or probe | Incoming tokens/s | Ongoing tokens/s | Sequences different from solo / 32 |
|---|---|---:|---:|---:|
| BF16 | vLLM | 3640.58 | 45.71 | 13 |
| BF16 | MuxRT | 4164.53 | 50.44 | 1 |
| BF16 | Repeat singleton projections | 3441.74 | 49.65 | 0 |
| BF16 | Concurrent projections | 3750.73 | 50.04 | 0 |
| NVFP4 | vLLM | 10716.83 | 109.76 | 12 |
| NVFP4 | MuxRT | 14217.09 | 120.61 | 0 |

Both solo controls agree for all 32 sequences per precision. For the
32-token BF16 prompt paired with 512 tokens, **both engines** switched
at generated index 14 from listing MinGW first after GCC to listing
Clang first. Their entire mixed streams for that request agree.
The other 12 BF16 differences and all 12 NVFP4 differences were
between paired vLLM and the common solo streams. Agreement with solo
measures stability. It cannot establish correctness on scored tasks.

## BF16 projection experiments

The first private worker repeats the four projection reductions for
the singleton. The second uses disjoint activation rows and a separate
CUDA stream for singleton GEMV, with events protecting the input and
output of each projection. Both preserve solo output on this panel.
On the [five-pair timing workload](../../README.md), prefill reached
4068.04 and 4321.15 tokens/s respectively against 4654.39 for vLLM.
Ongoing decode reached 45.65 and 46.19 against 42.19. Both workers
followed the solo completion instead of the mixed reference at index
14. Neither worker was promoted.

## Quality

The separate scored panels use 110 ms arrivals. The BF16 production
worker scored 54/64 on both, with the same correct items as full
reduction vLLM. All other stream differences from that control began
after a shared stop. Historical MuxRT scored 55/64 on the independent
panel, retaining lookup/9 where the current worker fails.

The NVFP4 production
worker retained all correct answers from the original default vLLM
control on both panels (28 and 38 out of 64). The fresh default
control scored the same totals, exchanging one correct answer on the
independent panel. Across two cache histories and three vLLM scheduler
caps, the union includes 35 and 40 successful requests. MuxRT missed
seven original requests covering four distinct tasks and two
independent requests covering two more. Three original lookups run
twice. No single control achieved the union score.

## Reproduction

Use the [parent setup](../README.md), a fresh vLLM cache for BF16
and the original math-preview CLI. Run GPU jobs one at a time.
Both archival checks exit nonzero for outstanding experimental timing
and quality regressions.

```bash
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
d=$(mktemp -d)
for arm in mlp overlap; do
    python3 "$T/peer_$arm.py" "$BIN" "$d/$arm"
    cli="$d/$arm/bin/muxrt"
    python3 "$T/prefill_slice.py" "$BF" "$cli" "$d/$arm/bf16.json" --mixed --peers --slice-ms 0
    python3 "$T/prefill_slice.py" "$BF" "$cli" "$d/$arm/bf16-timing-final.json" --mixed --staggered --slice-ms 0
done
VLLM_CACHE_ROOT="$d/cache" "$VLLM_PY" "$T/staggered_vllm.py" "$BF" "$d/bf16-vllm.json" --peers --full-reduction
env -u VLLM_CACHE_ROOT "$VLLM_PY" "$T/staggered_vllm.py" "$FP" "$d/nvfp4-vllm.json" --peers
mkdir -p "$d/native/bin" "$d/native/holdout"
cp "$BIN" "$d/native/bin/muxrt"
sh extensions/dense-cuda/build.sh "$d/native/plugins"
for panel in quality holdout; do
    out="$d/native"
    if [ "$panel" = holdout ]; then out="$out/holdout"; fi
    python3 "$T/prefill_slice.py" "$BF" "$d/native/bin/muxrt" "$out/bf16-quality-final.json" --staggered --mixed --slice-ms 0 "--$panel"
done
python3 "$T/check_paired_stock.py" "$BF" "$FP"
python3 "$T/check_paired_quality.py" "$BF" "$FP"
```
