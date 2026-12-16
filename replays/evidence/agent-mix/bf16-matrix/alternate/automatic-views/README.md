# Workload-selected BF16 views with stock descriptors

The release host and worker from 7636e6ac ran on an RTX 5060 Ti 16 GB
with CUDA 13, CUTLASS and FlashInfer headers. Both plugins used the
repository descriptors. No storage profile, layout, synthetic probe
length or view ceiling was pinned. We set each total pool budget to
the peak observed for SGLang in the prior
[expanded views experiment](../expanded-views/README.md). The reference
uses the same configuration as that experiment. Its process group
is sampled against the budget, while the native resolver also enforces
the budget on its own allocations.

Calibration is explicit and precedes the timed runs. Each deployment
used one four-way batch of 64-token requests from seed 94724631 with
`compare_profiles` enabled. The worker used its 256-row synthetic probe
for matrix placement. The host compared completed service batches. The
checker uses a different seed, 93624173, on all eight holdout bursts.
Both native launches resolved the original tuned deployment afresh.

| Model | Pool MiB | Winning view MiB | Winning total µs | Next best µs | Peak MiB native / SGLang |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 2884 | 588 | 211937 | 212244 | 2318 / 2884 |
| SmolLM2-1.7B-Instruct | 5328 | 1056 | 503483 | 503966 | 4846 / 5328 |

Each winner was a lower grant between the regular tier and the maximum.
The timing gaps are under 0.2%. An independent fresh import and
calibration of Qwen3 selected 840 MiB instead of 588 MiB. This extra
report is in recalibration.json.gz. The timed comparisons above both
use the initial calibration.
The largest SmolLM2 candidate delivered its first output sooner during
calibration but took longer overall. Minimizing completion time alone
does not guarantee a prefill improvement.

| Model | First engine | Input tok/s native / reference | Gain | Decode tok/s native / reference | Gain | Exact answers both |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | SGLang | 25902.99 / 15253.74 | 69.81% | 1255.56 / 1080.87 | 16.16% | 17 / 32 |
| Qwen3-0.6B | MuxRT | 25768.22 / 15664.93 | 64.50% | 1278.40 / 1080.68 | 18.30% | 17 / 32 |
| SmolLM2-1.7B-Instruct | SGLang | 9492.10 / 9217.02 | 2.98% | 525.93 / 449.27 | 17.06% | 21 / 32 |
| SmolLM2-1.7B-Instruct | MuxRT | 9610.30 / 9030.89 | 6.42% | 527.39 / 449.18 | 17.41% | 21 / 32 |

Qwen3 passed the point-estimate gate in both orders. The first decode
gain has a paired 95% interval of 14.86–17.07%. Its visible outputs
agreed through EOS. SmolLM2 missed both prefill gates. Its add/1 and
sort/6 sequences differed before EOS. The sets of correct tasks agreed
within each comparison. Native token IDs matched the prior expanded
views run on both models. These checks cover a small synthetic panel.

## Reproduction

Use the [matched streaming setup](../sglang/README.md#replay) with
a fresh working directory OUT and the native binary BIN. Run separately
for each model using its pool limit. To check the existing archives
instead, point OUT to the corresponding model subdirectory and run
only the last command. The SmolLM2 check exits with status 1.

```bash
T=replays/benchmarks/native_stock
MODEL="$HOME/models/Qwen3-0.6B"
PROFILE=extensions/dense-cuda/qk-norm/plugin.json
BUDGET=2884
# For SmolLM2-1.7B-Instruct use plain/plugin.json and 5328 MiB.
mkdir -p "$OUT"
export MUXRT_CPU_PLACEMENT=pair MUXRT_CACHE="$OUT/cache"
python "$T/profile_layouts.py" "$BIN" "$MODEL" "$PROFILE" "$BUDGET" \
  --prepare-bundle "$OUT/bundle" > "$OUT/calibration.json"
opts=(--isolate-first --width 4 --budget-mib "$BUDGET" --seed 93624173 --sequence-profile "$PROFILE")
for name in bf16-sglang bf16-muxrt bf16-reverse-muxrt bf16-reverse-sglang
do
  engine=(--sglang)
  if [[ "$name" == *muxrt ]]; then
    engine=(--binary "$BIN" --calibrated-bundle "$OUT/bundle")
  fi
  python "$T/client_burst.py" "$MODEL" "$OUT/$name.json" "${opts[@]}" "${engine[@]}"
done
python "$T/check_client_burst.py" "$OUT" "$MODEL" bf16 --sglang --engine-target "${opts[@]}"
```
