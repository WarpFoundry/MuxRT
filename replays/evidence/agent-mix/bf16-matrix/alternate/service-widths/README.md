# BF16 service performance by active width

RTX 5060 Ti 16 GB, CUDA 13 and vLLM 0.35.0. Compare the stock BF16
weights and BF16 KV with full reductions, greedy token sampling, four
1024-token slots, no pruning, no speculative decoding and no prefix reuse.
The native build includes CUTLASS and FlashInfer and uses pair placement.
The archival baseline is 1956f8c2. The separate experiment applies
`gzip -dc separate.patch.gz | git apply` from the repository root using
the patch from this directory and the tree at fd3bba80. It measures retained
and freshly restored projections independently and also considers short
tiles for retained views. The patch is outside the product.

The two stages used different service launches. Each stage ran vLLM,
MuxRT, MuxRT and vLLM sequentially per cell. Each launch includes one
warm-up burst, then the same 32 exact-answer questions with isolated
one-token requests alternating with 64-token streams. Use the same
seed and model chat profile for both clients. MuxRT uses a separately
installed descriptor with `bf16_prefill_cache` enabled. Set
`bf16_prefill_probe_tokens` to the nearest integer mean total input
length for the workload. The profiles are therefore workload-specific.

| Checkpoint | Active width | Prompt totals | Probe | Budget MiB | Grant depth in layout ID |
|---|---:|---|---:|---:|---:|
| SmolLM2-1.7B-Instruct | 2 | 125, 138 | 132 | 4600 | 19 |
| SmolLM2-1.7B-Instruct | 4 | 263 | 263 | 4600 | 19 |
| Qwen3-0.6B | 2 | 85, 99 | 92 | 2068 | 11 |
| Qwen3-0.6B | 4 | 184 | 184 | 2068 | 11 |

## Input and decode throughput gains over vLLM

The final number in the case name is active width. The input deletion
range omits each matched burst once. The actual gate includes every
request and uses unrounded values. The memory column reports process-group
peaks sampled every 20 ms, MuxRT first. Both engines retained the same
correct answer sets in every pair. This small panel cannot establish
overall accuracy. See the raw JSON for complete token IDs and timing.

| Case | First engine | Input % | Input deletion range % | Decode % | Correct / 32 | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| base-Qwen3-2 | vLLM | +86.45 | +47.01 to +92.28 | +29.06 | 17 | 1870 / 2022 |
| base-Qwen3-2 | MuxRT | +33.10 | +31.79 to +34.52 | +27.69 | 17 | 1870 / 2022 |
| base-Qwen3-4 | vLLM | +88.18 | +38.56 to +98.46 | +21.76 | 17 | 1870 / 2022 |
| base-Qwen3-4 | MuxRT | +38.76 | +32.79 to +41.53 | +23.02 | 17 | 1870 / 2022 |
| base-SmolLM2-2 | vLLM | -12.50 | -13.59 to -11.94 | +23.75 | 21 | 4398 / 4552 |
| base-SmolLM2-2 | MuxRT | -11.51 | -13.29 to -11.02 | +24.40 | 21 | 4398 / 4552 |
| base-SmolLM2-4 | vLLM | +10.00 | +8.45 to +11.52 | +22.12 | 21 | 4398 / 4552 |
| base-SmolLM2-4 | MuxRT | +5.74 | +4.61 to +6.39 | +23.36 | 21 | 4398 / 4552 |
| separate-Qwen3-2 | vLLM | +47.86 | +44.33 to +49.10 | +28.45 | 17 | 1870 / 2022 |
| separate-Qwen3-2 | MuxRT | +45.18 | +42.28 to +47.73 | +27.78 | 17 | 1870 / 2022 |
| separate-Qwen3-4 | vLLM | +40.05 | +34.71 to +46.55 | +21.80 | 17 | 1870 / 2022 |
| separate-Qwen3-4 | MuxRT | +25.75 | +22.67 to +29.65 | +21.02 | 17 | 1870 / 2022 |
| separate-SmolLM2-2 | vLLM | -10.39 | -11.12 to -9.62 | +23.70 | 21 | 4398 / 4552 |
| separate-SmolLM2-2 | MuxRT | -3.89 | -6.35 to -2.83 | +23.78 | 21 | 4398 / 4552 |
| separate-SmolLM2-4 | vLLM | +5.51 | +3.67 to +6.68 | +21.10 | 21 | 4398 / 4552 |
| separate-SmolLM2-4 | MuxRT | +13.36 | +11.47 to +15.34 | +21.18 | 21 | 4398 / 4552 |

Qwen3 passes both orders at both widths in these runs. One vLLM burst
took 46.36 ms at width two. Compilation ran on the host during part of
the baseline sweep, so the larger gains in that sweep need particular
caution. Removing any single pair still leaves both Qwen3 input gains
above 10%. The second sweep used fresh launches after compilation.
SmolLM2 misses the input target at both widths. One token differs before
EOS on add/1. All baseline Qwen3 disagreements are after EOS.

Relative to the original native process the experiment changed isolated
input throughput by +1.73% and +1.07% on two-way SmolLM2 and +0.66% and
+0.32% on two-way Qwen3. At width four SmolLM2 lost 0.95% and 1.24%,
and Qwen3 lost 3.33% and 2.19%. Measurements from separate processes
can drift. All native token sequences across corresponding orders matched.
Keep the current direct projection policy. The independent sparse sampling
fix remains in the backend. The [CUDA checks](exact.txt) cover the
experimental path.

## Recheck

From the repository root, use an installed model directory matching the
checkpoint hashes and the same device. Set MODE to base or separate.
The checker returns 1 for a missed target. Change the budget, width,
checkpoint and profile together according to the table. The profile name
is qk-norm for Qwen3 and plain for SmolLM2.

```sh
T=replays/benchmarks/native_stock
ROOT=replays/evidence/agent-mix/bf16-matrix/alternate/service-widths
MODE=base
MODEL="$HOME/models/SmolLM2-1.7B-Instruct"
WIDTH=2
python "$T/check_client_burst.py" "$ROOT/$MODE/${MODEL##*/}-$WIDTH" "$MODEL" bf16 \
  --engine-target --isolate-first --budget-mib 4600 --width "$WIDTH" --seed 93624173 \
  --sequence-profile extensions/dense-cuda/plain/plugin.json
```

To recollect, call `client_burst.py MODEL OUTPUT` with the same options
except `--engine-target`. Add `--binary PATH` for MuxRT and set
`MUXRT_CPU_PLACEMENT=pair`. Use a private cache for each build.
