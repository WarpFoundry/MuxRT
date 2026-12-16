# Paged BF16 attention and projection workspace

This is an internal regression check on an RTX 5060 Ti. Each row compares
four independent MuxRT starts in old / new / new / old order, 32 requests
at width four, 64 output tokens each, seed 20261229. Each stream is paired
with an isolated first token. The percentages use pooled stage times.
The two full-window controls bypass the paged projection.

| Job | Change | Prefill % | Decode % | Total % | Sampled peak MiB, both |
|---|---|---:|---:|---:|---:|
| full-gqa | original to compact | +0.14 | +0.45 | +0.41 | 2542 |
| full-mha | original to compact | +0.74 | −0.04 | −0.08 | 4462 |
| paged-explicit | original to compact | −2.30 | +0.03 | +0.01 | 612 |
| direct-dense | automatic to direct | +2.06 | +0.12 | +0.08 | 612 |
| shared-dense | automatic to shared | −0.07 | −0.19 | −0.20 | 612 |
| direct-moe | automatic to direct | +2.24 | −0.10 | 0.00 | 2884 |
| shared-moe | automatic to shared | +3.60 | −0.61 | −0.55 | 2884 |

The original worker predates `51668733` (compact routes and zero correction
elision). Both needed explicit BF16 pages on the generic dense checkpoint.
The automatic build at `f56c889c` resolves those pages at four sessions.
The direct intermediate build writes projection columns with a separate
FP32 attention buffer still reserved. The shared worker at `ec033634`
removes that allocation. Both direct and shared comparisons start from the
automatic build. Their gains cannot be added. All paged runs here keep
FP32 vocabulary scores, FP32 accumulation and ordinary BF16 weights. The
optional lossless MoE pack and BF16 vocabulary rounding are disabled.

The same 32 output sequences per checkpoint reproduced across all applicable
builds. Small timing changes run in both directions. These data establish
output parity on these prompts and lower plan reservations, with no
consistent decode improvement. They do not qualify any external speed target.

## Recheck

Run from the repository root on the measurement GPU. Set GQA to Qwen3-0.6B,
MHA to SmolLM2-1.7B-Instruct, SMALL to SmolLM2-135M-Instruct and MOE to
the original Huihui-MoE-1B-A0.6B-SFT with the omitted tied head.

```sh
e=replays/evidence/agent-mix/bf16-matrix/paged-columns
export PYTHONPATH="$PWD/replays/benchmarks/native_stock:$PWD:${PYTHONPATH:-}"
python "$e/verify.py" "$GQA" "$MHA" "$SMALL" "$MOE"
```

For the live admission test use the automatic and shared installations as
OLD and NEW, each with the bundled descriptors. Keep the same device and
storage policy. The test resolves each build at its exact resident plus work
limit, rejects one MiB less and verifies the old build rejects the new
limit. It then compares four eight-token generations with opening lengths
17, 31, 64 and 128 and verifies a shared opening of width four.

```sh
export MUXRT_LOCAL_STORAGE=reference MUXRT_CPU_PLACEMENT=pair
unset MUXRT_MODEL_PLUGINS MUXRT_COOPERATIVE_YIELD
for model in "$SMALL" "$MOE"; do
    python "$e/limits.py" "$OLD/bin/muxrt" "$NEW/bin/muxrt" "$model"
done
```

Measured admission limits fell from 826 to 824 MiB for the dense model
and from 3082 to 3078 MiB for MoE. All IDs matched. These limits include
16 MiB of work and the planner's rounding. They differ from the process
peaks sampled at 20 ms in the table.
