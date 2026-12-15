# NVFP4 generation across vLLM compilation caches

On one RTX 5060 Ti, recompiling the same NVFP4 checkpoint in a fresh
vLLM cache changed 23 of 64 first tokens at a scheduler budget of 128.
The input IDs, output lengths, engine version, KV configuration and
reported reduction settings passed the [same checks](../README.md)
as the first replay. Each budget retained its original AOT cache key.
The compiled artifacts carried different kernel metadata.

| vLLM 0.35.0 budget | Cache | RMS warps 0 / 1 | Short / 32 | Lookup / 32 | Changed first tokens vs original, short / lookup |
|---|---|---|---:|---:|---|
| Default 2048 | Original | 8 / 16 | 24 | 4 | — |
| Default 2048 | Fresh | 8 / 16 | 24 | 4 | 0 / 0 |
| 128 | Original | 8 / 16 | 24 | 4 | — |
| 128 | Fresh | 16 / 8 | 24 | 10 | 3 / 20 |
| 320 | Original | 16 / 16 | 23 | 6 | — |
| 320 | Fresh | 16 / 16 | 23 | 6 | 0 / 0 |

The two columns of warp counts follow the generated kernel suffixes
`fused_add_rms_norm_scaled_fp4_quant_0` and `_1`. Each warp has 32
threads. Changing the parallel reduction can change floating-point
rounding. This experiment records an association. Other generated code
and tuning choices may also vary. The first token differs before any
generated text can feed back into the prompt. No speed comparison uses
these extra quality runs.

The [native worker](../full-cache/README.md) scored 24 and 4, with
the same trimmed answers as both default controls. It missed add/6 and
inventory 5, 25 and 35 relative to the fresh 128 control. Inventory
questions repeat twice. The short score alone hides a swap in correct
answers. The verifier retains all six controls, including both 128
builds, and applies the same exact answer rule to every engine.
The native worker still fails `--require-parity`.

## Reproduction

Use the parent replay environment. Start with an empty vLLM cache
directory. FlashInfer's separate tuning cache remained in place. Each
process uses one warmup and 32 staggered pairs. Replay the same commands
against the existing cache for the original arm. Preserve both logs
and receipts when comparing new builds. Autotuning may select a
different configuration even under a matching cache key.

```bash
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
export VLLM_CACHE_ROOT="$(mktemp -d)"
for cap in 320 128 0; do
  name="nvfp4-quality-$cap"
  "$VLLM_PY" "$T/staggered_vllm.py" "$FP" "$name.json" --quality --cap "$cap" >"$name.log" 2>&1 || exit 1
  python3 "$T/nvfp4_profile.py" "$name.log" "$VLLM_CACHE_ROOT" "$name.json" >"fresh-$cap.json" || exit 1
done
python3 "$T/check_nvfp4_reductions.py" "$FP"
```

The final command audits committed data on CPU. The profile reader
extracts embedded JSON from the logged vLLM 0.35.0 AOT file. It never
executes that file. Each JSON profile records the SHA256 of the AOT
file, the raw quality receipt and individual kernel identifiers. The
original receipts are in the parent directory. Fresh receipts use the
same naming scheme here. Only the metadata and receipts are archived.
Rechecking a compiler artifact hash requires the original local cache.
