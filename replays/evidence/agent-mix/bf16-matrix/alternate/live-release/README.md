# Native BF16 release against SGLang and vLLM

**The historical accuracy check failed.** All eight current comparisons
passed on seed 20261229. On seed 20261217 the current SmolLM2 deployment
still misses one arithmetic answer solved by SGLang. The combined command
below returns 1.

One RTX 5060 Ti ran the native-chat CLI built at caef0a53 with the CUDA
worker from b6d4eb75 (CUTLASS and FlashInfer headers), SGLang 1.0.0 and
vLLM 0.35.0. The CLI SHA-256 was
`6dd2c983ad3be51ad96268024e35eee10d22e7450cb2ca3cecb2d7db6f45f205`.
The worker SHA-256 was
`50bac80c08a75c8ac8e10f62d72bd3db58ac4d4b785e7b0a604cb903864e915d`.

Each matched pair uses the original weights, full BF16 reductions, BF16
KV, greedy generation, four 1024-token slots and the same memory budget.
No pruning, prefix reuse, quantization or speculative decoding. The CLI
used pair CPU placement. We tuned on seed 94724631 with a 2% completion
tolerance, separately for each budget. SGLang comparisons included both
profiles. The tighter vLLM budgets used the resolved single-copy profile.

## Measured throughput

The two values are reference-first and native-first. Each order measures
eight bursts of four requests after warmup. Input counts tokens through
the last delivery of an isolated one-token probe. Decode counts tokens
after all four streams start. Overall uses all 64 output tokens per stream.
All clocks are client-side and exclude startup. Peaks are native/reference
with 20 ms sampling, which may miss short spikes.

| Model | Reference | Budget MiB | Input gain | Decode gain | Overall gain | Peaks MiB |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | SGLang | 2884 | 63.20%, 84.05% | 17.26%, 17.72% | 18.72%, 19.99% | 2574 / 2884 |
| Qwen3-0.6B | vLLM | 2100 | 20.48%, 82.80% | 19.51%, 21.42% | 19.58%, 22.05% | 1806 / 2022 |
| SmolLM2-1.7B-Instruct | SGLang | 5328 | 20.26%, 13.40% | 17.76%, 17.57% | 17.83%, 17.53% | 5134 / 5328 |
| SmolLM2-1.7B-Instruct | vLLM | 4600 | 12.01%, 19.91% | 20.22%, 20.29% | 19.56%, 19.86% | 4078 / 4552 |

The point estimates clear 10% input and 15% decode. The first vLLM
comparisons have paired 95% bootstrap lower bounds of 9.68% and 9.29%
for input. The reverse Qwen3 input interval is wide at 20.39–184.40%.
The panel is small and the point estimates should not be extrapolated.
No measurement window overlaps another. Native layouts in table order
were prefill-measured-256-840mib, -7, -1352mib and -9 (same prefix).

## Output retention

Both engines in each pair solved the same 17 of 32 tasks. MuxRT token IDs
matched across both budgets and orders per checkpoint. Before EOS, one
Qwen3 response differed from each reference per order. One SmolLM2
response differed from vLLM per order. SmolLM2 matched SGLang before EOS.

For each prior seed we replayed the entire 32-request panel on both
current SmolLM2 deployments without retuning. Only correctness is compared
to historical reference responses. The gate uses the union of tasks
solved by the two archived reference orders at the matching budget.

* Seed 20261217, [SGLang](../completion-slack/README.md#reproducing-the-lost-answer).
  MuxRT retained 19/20. For add/1 it returned 126723 instead of 126713.
* Seed 20261218, [vLLM](../paired-release/README.md). MuxRT retained
  19/19 including the leading zero on copy/6. This single replay does
  not isolate which change helped.

The opposite-budget diagnostic runs showed the same lost and retained
tasks. Their timings are excluded from all speed comparisons.

## Verification and reproduction

Use the same GPU, driver, checkpoints and benchmark environment. The
checker validates file hashes, device identity, schedules, precision,
runtime settings, calibration, sampled memory and client clocks.

```bash
T=replays/benchmarks/native_stock
A=replays/evidence/agent-mix/bf16-matrix/alternate
Q=Qwen3-0.6B
S=SmolLM2-1.7B-Instruct
python "$T/check_bf16_release.py" "$A/live-release" --seed 20261229 \
  --case "$HOME/models/$Q" extensions/dense-cuda/qk-norm/plugin.json 2884 2100 \
  --case "$HOME/models/$S" extensions/dense-cuda/plain/plugin.json 5328 4600 \
  --history "$S" sglang "$A/completion-slack/2/$S" 20261217 \
  --history "$S" vllm "$A/paired-release/vllm/$S" 20261218
```

For new measurements use the [paired commands](../paired-release/README.md#selection-and-reproduction)
with the budgets above, evaluation seed 20261229 and a fresh OUT directory
per reference and model under ROOT/REF/NAME. Keep the calibration seed
unchanged. For each SmolLM2 deployment keep its cache and run the
following after the eight comparisons, then check ROOT in place of
the archived directory.

```bash
for seed in 20261217 20261218
do
    python "$T/client_burst.py" "$MODEL" "$OUT/history-$seed.json" \
        --seed "$seed" --width 4 --isolate-first --budget-mib "$BUDGET" \
        --sequence-profile "$PROFILE" --binary "$BIN" --calibrated-bundle "$OUT/bundle"
done
```
