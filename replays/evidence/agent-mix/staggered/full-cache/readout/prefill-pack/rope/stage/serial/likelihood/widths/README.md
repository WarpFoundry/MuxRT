# Fused NVFP4 normalization and projection sensitivity

These private workers retain the [deployed](../../packed/README.md)
weight layout, BF16 residual boundaries, E2M1 packing and original
single-device greedy policy. They use the [earlier multiply-add
order](../../../../../../../../rms-trees/README.md) for the 16-warp
post-attention RMSNorm and either 8 or 16 warps at the next input.
Unlike the earlier prefill experiment, this applies to packed inputs
in both prefill and decode. Widths are fixed for the entire run.
The checkpoint, prompt and decoding settings remain unchanged.

## Canonical prefixes

Using the [same panel](../README.md), we compare each width with the
fresh compilation that used the corresponding RMSNorm layout. All
1,659 positions include the target and winning log probabilities.
The deployed 8/16 worker differed at 36 winners for fresh 128 and 25
for fresh 320.

| Worker | vLLM budget | MuxRT correct | vLLM correct | Different winners | Positions above 1e-5 absolute error |
|---|---:|---:|---:|---:|---:|
| 16/8 | 128 | 1594 | 1594 | 0 | 0 |
| 16/16 | 320 | 1588 | 1588 | 21 | 44 |

The largest 16/8 error is 1.02e-6 or less. Both engines have answer
perplexity 1.579278 at this setting. At 320, four targets are correct
only in MuxRT and four only in vLLM.

## Mixed generation

All requests run for 64 tokens. As in the deployed replay, the original
panel counts repeated lookup prompts twice. The last two columns compare
each worker with the corresponding fresh vLLM control.

| Worker | Panel | Correct / 64 | Different first tokens | Different item grades |
|---|---|---:|---:|---:|
| 16/8 | Original | 34 | 0 | 0 |
| 16/8 | Independent | 34 | 0 | 0 |
| 16/16 | Original | 29 | 14 | 4 |
| 16/16 | Independent | 33 | 4 | 4 |

16/8 recovers add/6, 5, 25, 35 and lookup/27. It still misses lookup/2
and loses sort/2 and independent lookups 0, 7, 9, 16 and 20 relative
to deployment. No worker is selected using the answer key. Keep the
deployment and all six original controls. This replay measures no speed.

## Projection diagnostic

We kept the 16/16 MuxRT results and the fresh 320 vLLM AOT artifact
fixed. A private copy of the 64-entry FlashInfer cache repeats the
[projection intervention](../../../../../../../../rms-trees/shape/gemm/ablation/README.md)
for the 256-row bucket. MLP down uses tactic 12 and attention output
uses tactic 8 in place of 19. These IDs are local to this environment.
The archive binds the changed run to the AOT hash and checks the two
changed entries against the earlier intervention. The startup log
confirmed the private cache and 64 loaded entries. This does not count
individual kernel launches.

All 21 winner differences and all 44 positions over tolerance disappear
in this diagnostic. Answer perplexity becomes 1.693207 on both sides,
compared with 1.715454 for the unchanged vLLM control. This comparison
isolates the combined impact of the two choices. The modified reference
is excluded from all acceptance and performance results.

## Reproduction

Use the parent replay environment and the original CLI at 7fffe08b.
Set VLLM_CACHE_ROOT to the recorded fresh compilation cache. Run each
command on an idle GPU. The last command checks the archived gzip files.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
d=$(mktemp -d)
for w in 8 16; do
    cap=128
    if [ "$w" = 16 ]; then cap=320; fi
    "$PY" "$T/packed_widths.py" "$CLI" "$d/s$w" "$w" --scores
    "$PY" "$T/answer_likelihood.py" "$FP" "$d/score-$w.json" --native "$d/s$w/bin/muxrt" --cap "$cap"
    "$PY" "$T/packed_widths.py" "$CLI" "$d/w$w" "$w"
    mkdir "$d/w$w/holdout"
    for arm in quality holdout; do
        out="$d/w$w"
        if [ "$arm" = holdout ]; then out="$out/holdout"; fi
        "$PY" "$T/prefill_slice.py" "$FP" "$d/w$w/bin/muxrt" "$out/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 --chunk "$cap" "--$arm"
    done
done
fc="$HOME/.cache/flashinfer/autotune"
envdir=v2/f83631c85a9f5786
"$PY" "$T/down_tactic.py" "$fc/$envdir" "$d/down"
"$PY" "$T/down_tactic.py" "$d/down/$envdir" "$d/both" --output-projection
FLASHINFER_AUTOTUNE_CACHE_DIR="$d/both" "$OM" "$T/answer_likelihood.py" "$FP" "$d/private.json" --vllm observe --cap 320 >"$d/private.log" 2>&1
"$PY" "$T/width_projection.py" "$fc" "$d/both" "$VLLM_CACHE_ROOT" "$d/private.log" "$d/private.json" >"$d/projection.json"
"$PY" "$T/check_packed_widths.py" "$FP"
```
