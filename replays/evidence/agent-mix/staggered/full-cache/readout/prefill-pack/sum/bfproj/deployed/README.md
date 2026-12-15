# Full BF16 reductions in the dense CUDA package

Commit 04a38e07 adds an optional package setting. The same CUDA worker
served both precisions on a single RTX 5060 Ti. Only the full BF16
installation includes the setting. Each receipt names the packaged
worker and descriptor by SHA-256 and records the policy checked against
the resolved plan. The worker also checks it when loading the plan.

## Staggered arrivals

Both engines use the same checkpoint within each row, greedy decoding,
no pruning or speculation, BF16 KV, two sessions and no prefix reuse.
The [full BF16 control](../README.md) disables reduced BF16 matmul
reductions in the vLLM worker. NVFP4 uses the original public quantized
checkpoint with the default policy on each engine. All timing streams
match the corresponding archived vLLM 0.35.0 control.

| Precision | Engine | Incoming tokens/s | Ongoing tokens/s | First token ms |
|---|---|---:|---:|---:|
| BF16 full reductions | vLLM | 4654.39 | 42.19 | 206.26 |
| BF16 full reductions | MuxRT | 5174.53 | 47.97 | 185.52 |
| NVFP4 | vLLM | 16718.04 | 106.32 | 57.42 |
| NVFP4 | MuxRT | 18972.33 | 118.10 | 50.60 |

These medians measure the CLI service and async API with a 960-token
arrival during generation. Incoming rate divides prompt length by
time to first token. Ongoing rate measures generation between the
first and last tokens of the other request. Both include scheduling
and contention. Results are specific to this workload.

## Quality

The BF16 package reproduced the private full-reduction trial on all 48
inventory prompts, each at unsplit, 128 and 320 budgets in both orders.
Item lookup/10 consistently answered 681 instead of 546. Original
mixed-arrival grades match vLLM item by item at 28/32 short and 26/32
inventory. The original inventory set repeats 16 items twice.
On 64 independent mixed arrivals MuxRT scored 28/32 and 27/32 against
vLLM at 28/32 and 26/32. MuxRT retained every correct answer. Only
lookup/9 changed grade, returning the expected 490 instead of 690.
This panel uses the same 32 inventory prompts as the independent
part of the budget sweep, so the two checks are not independent samples.

NVFP4 reproduced the previous worker's complete quality streams.
Original scores were 24/32 short and 4/32 inventory. Independent
scores were 24/32 and 14/32. Across archived vLLM configurations
the strict retention check still fails on add/6, 5, 25, 35, lookup/2
and lookup/27. All six diverge at token zero.

## Reproduction

Use the CUDA 13 setup and separate vLLM cache from the parent replay.
Set BIN to the CLI, BF and FP to the local checkpoint directories,
and VLLM_PY to the vLLM interpreter. Run each GPU command alone.

```sh
T=replays/benchmarks/native_stock
work=$(mktemp -d)
mkdir -p "$work/base/bin" "$work/holdout"
cp "$BIN" "$work/base/bin/muxrt"
sh extensions/dense-cuda/build.sh "$work/base/plugins"
cp -r "$work/base" "$work/full"
sed -i '2i\  "bf16_reduction": "full",' "$work/full/plugins/qk-norm/plugin.json"
full="$work/full/bin/muxrt"
base="$work/base/bin/muxrt"
python3 -m tests.plugins.native_grouped "$full" "$BF"
python3 -m tests.plugins.native_grouped "$base" "$BF"
python3 "$T/chunk_invariance.py" "$full" "$BF" "$work/full.json" --require-invariance
export PYTHONPATH="$PWD/$T"
"$VLLM_PY" "$T/staggered_vllm.py" "$BF" "$work/holdout/bf16-quality-vllm-0.json" --holdout --full-reduction
for mode in bf16 nvfp4; do
    model=$BF
    cli=$full
    if [ "$mode" = nvfp4 ]; then
        model=$FP
        cli=$base
        python3 -m tests.plugins.native_grouped "$cli" "$model"
    fi
    python3 "$T/prefill_slice.py" "$model" "$cli" "$work/$mode-timing-final.json" --staggered --mixed --slice-ms 0
    python3 "$T/prefill_slice.py" "$model" "$cli" "$work/$mode-quality-final.json" --staggered --mixed --slice-ms 0 --quality
    python3 "$T/prefill_slice.py" "$model" "$cli" "$work/holdout/$mode-quality-final.json" --staggered --mixed --slice-ms 0 --holdout
done
python3 "$T/check_deployed_reduction.py" bf16 "$BF"
python3 "$T/check_deployed_reduction.py" nvfp4 "$FP"
```

The final two commands audit the committed receipts. The NVFP4
command returns nonzero to report missed answers.
