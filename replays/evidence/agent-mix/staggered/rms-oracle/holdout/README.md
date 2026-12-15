# NVFP4 checks on unseen inputs

This panel was defined after the [post-attention experiment](../README.md).
The earlier lookup gain did not transfer. On the original 16 questions
repeated twice, the trial improved from 4 to 10 correct out of 32.
On 32 new lookup questions it declined from 14 to 9. The trial gained
one new short answer. Keep the production reduction unchanged.

## Workload and controls

We kept Qwen3-4B NVFP4 on the RTX 5060 Ti and the original chat template.
A new seed produces eight examples each of copying, counting, sorting
and addition. Each lookup builds its own inventory with distinct
three-digit values and asks about a random row. The table lengths
cycle through 48, 64, 80 and 96 rows (463, 607, 751 and 895 tokens).
This varies both prompt contents and lengths, so the experiment cannot
attribute changes to either factor alone.

The verifier checks all 64 input arrays are unique and absent from
the original panel. Separate digests pin token IDs and expected answers.
The prior worker binaries were reused without tuning on these questions.
For each vLLM build the verifier checks the checkpoint, runtime settings,
AOT file hash, kernel metadata and receipt digest against the
[original compilation study](../../nvfp4-reductions/README.md).
Each arm runs a warmup pair and then 32 pairs, with the second prompt
arriving 110 ms later. Both requests generate 64 tokens. The
[original scoring rules](../../README.md) apply up to the first stop.

| Worker | Short / 32 | Lookup / 32 |
|---|---:|---:|
| MuxRT production | 24 | 14 |
| MuxRT post-attention experiment | 25 | 9 |
| vLLM default, original cache | 24 | 14 |
| vLLM 128, original cache | 24 | 14 |
| vLLM 320, original cache | 24 | 9 |
| vLLM default, fresh cache | 24 | 14 |
| vLLM 128, fresh cache | 24 | 10 |
| vLLM 320, fresh cache | 24 | 9 |

Compared with the deployed worker, the trial lost seven lookups and
gained two plus one addition problem. The deployed worker retained
all items passed by the original controls but missed lookup/2 versus
fresh default and lookup/27 versus fresh 128. These indices identify
the generated problems, not the requested warehouse numbers. Neither
worker satisfies strict item parity across both caches.

## Reproduction

Use the parent environment, the two native workers and both saved
vLLM caches. A newly compiled artifact may choose different reductions.
`BIN` is the deployed CLI and `TRIAL` is the private post-attention
CLI. The checker reads the archived receipts. The final option
`--require-parity trial` enforces zero lost items against every control.

```bash
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
for arm in base trial; do
  exe="$BIN"
  if [ "$arm" = trial ]; then exe="$TRIAL"; fi
  python3 "$T/prefill_slice.py" "$FP" "$exe" "$arm.json" --staggered --mixed --slice-ms 0 --holdout
done
for arm in original fresh; do
  export VLLM_CACHE_ROOT="$ORIGINAL_CACHE"
  if [ "$arm" = fresh ]; then export VLLM_CACHE_ROOT="$FRESH_CACHE"; fi
  for cap in 0 128 320; do
    name="$arm-$cap"
    "$VLLM_PY" "$T/staggered_vllm.py" "$FP" "$name.json" --holdout --cap "$cap" >"$name.log" 2>&1 || exit 1
    python3 "$T/nvfp4_profile.py" "$name.log" "$VLLM_CACHE_ROOT" "$name.json" >"$name-profile.json" || exit 1
  done
done
python3 "$T/check_rms_holdout.py" "$FP"
```
