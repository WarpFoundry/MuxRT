# BF16 attention precision and first-token decisions

We repeated the [vLLM comparison](../paired-release/README.md) on an
RTX 5060 Ti with the original SmolLM2-1.7B-Instruct checkpoint and
vLLM 0.35.0. The native-chat host stayed at 11249256. Workers used
CUDA 13 with CUTLASS and FlashInfer activation headers. Both engines
used BF16 model and KV storage, full reductions, four 1024-token slots,
greedy output, no pruning, no prefix reuse and no speculative decoding.
A fresh native calibration per worker used seed 94724631, a 4600 MiB
budget and 2% completion tolerance. Clients used seed 20261218,
eight four-request bursts after warmup and both engine orders.

## Diagnosis

Worker 274d4371 in `before` lost copy/6 on this previously seen panel.
vLLM correctly preserved the first zero of the 24-digit answer. Native
output began at the next digit. All 32 first-token decisions per engine
were stable across both orders, one-token probes and 64-token streams.

The two score reports are separate one-output replays. Neither supplied
timings or answers to the comparison. The first-choice script checks that
each replay reproduces all 32 original first tokens of its own engine.
vLLM returned equal log probabilities of −0.80404222 for tokens 32 and
37 and selected 32 (zero). The instrumented native worker selected 37
(five). Before vocabulary rounding its logits for 32 and 37 were
18.169315 and 18.232555. After rounding they were 18.125 and 18.25.
There was a unique maximum. A change to native tie breaking would not
explain this case. Absolute logits and log probabilities are different
quantities and only the ordering within each engine is compared.

## Correction

Worker 6d53d02e adds the second BF16 term for the unnormalized attention
probabilities during both prefill and decode on the shared 64-channel
MHA path. It keeps the FP32 running denominator and accumulators, the
same BF16 query, weights, KV pages and output format. It requires an
additional value product. No answer or token ID enters the policy.

The CUDA test in [mha64.cu](../../../../../../extensions/dense-cuda/tests/mha64.cu)
compares both versions to double-precision causal attention on the
same shuffled pages. For 19456 sampled output elements the RMS error
fell from 0.000233829 to 0.000186924. Maximum corrected error was
0.001951. The test also checks packed versus separate prompts, independent
decode, inactive lanes and output guards.

## Paired vLLM results

| Worker | First engine | Input gain | Decode gain | Overall gain | Native / vLLM correct | Native / vLLM peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Before | vLLM | 21.32% | 20.98% | 20.19% | 18 / 19 | 4078 / 4552 |
| Before | MuxRT | 21.63% | 21.36% | 20.87% | 18 / 19 | 4078 / 4552 |
| Corrected | vLLM | 22.51% | 20.97% | 20.54% | 19 / 19 | 4398 / 4552 |
| Corrected | MuxRT | 23.97% | 20.61% | 20.11% | 19 / 19 | 4398 / 4552 |

All corrected stream tokens matched vLLM in both orders. A layout
change complicates the timing comparison between native builds. The
resolver chose prefill-measured-256-9 before and prefill-measured-256-19
after, raising sampled native memory by 320 MiB. Both were below vLLM.
A separate corrected replay at the original layout also retained copy/6
and all other answers solved by vLLM. The two native builds were not
timed head to head. Peaks sampled every 20 ms can miss transients.

## Additional checks

The `other-seeds` directory contains single native runs with the worker
at 6d53d02e. The disposable installation explicitly used single-copy
storage, a 256-row probe with a 288 MiB ceiling and the same 4600 MiB
budget. All three runs selected prefill-measured-256-9. These tests
compare answers only and are excluded from the paired timing results.

| File | Seed | Native correct | Reference | Lost |
|---|---:|---:|---|---|
| replay | 20261218 | 19 | vLLM 19 in before | None |
| fresh | 20261228 | 16 | [SGLang 16](../overlap-panels/README.md) | None |
| prior | 20261217 | 19 | [SGLang 20](../completion-slack/README.md#reproducing-the-lost-answer) | add/1 |

The last run still returned 126723 rather than 126713. No task-specific
exception or substitution was used. These panels check specific regressions and do
not estimate general accuracy.

## SGLang 1.0.0 regression

We reused the exact corrected worker executable and stock descriptors
on seed 20261228, matching the [previous SGLang protocol](../overlap-panels/README.md).
The shared budget here was 5328 MiB and calibration compared both storage
profiles. The resolver selected prefill-measured-256-1352mib.

| First engine | Input gain | Decode gain | Overall gain | Native / SGLang correct | Native / SGLang peak MiB |
|---|---:|---:|---:|---:|---:|
| SGLang | 27.39% | 17.74% | 18.07% | 16 / 16 | 5134 / 5328 |
| MuxRT | 26.04% | 17.25% | 17.69% | 16 / 16 | 5134 / 5328 |

Both orders retained every answer solved by the reference. Unlike the
earlier run, one response differed before EOS (sort/6). Both answers
were incorrect. The two reference engines used different seeds and
budgets. Compare each native run to its paired reference only.

## Reproduction

Follow the [paired release instructions](../paired-release/README.md#selection-and-reproduction)
with each corresponding worker and seed. Set the local native package
descriptor to the stock value for the timed comparisons. Use
`--single-profile` only for vLLM. Do not use an instrumented binary
for any timed comparison. To audit the archives from the repository
root with the original checkpoint and device, run

```bash
T=replays/benchmarks/native_stock
ROOT=replays/evidence/agent-mix/bf16-matrix/alternate/probability-residual
MODEL="$HOME/models/SmolLM2-1.7B-Instruct"
PROFILE=extensions/dense-cuda/plain/plugin.json
opts=(--isolate-first --width 4 --sequence-profile "$PROFILE" --completion-slack-pct 2 --check-order --engine-target)
python "$T/check_client_burst.py" "$ROOT/after" "$MODEL" bf16 "${opts[@]}" --budget-mib 4600 --seed 20261218 --single-profile
python "$T/check_client_burst.py" "$ROOT/sglang" "$MODEL" bf16 "${opts[@]}" --budget-mib 5328 --seed 20261228 --sglang
for engine in native vllm; do
  python "$T/first_choice.py" "$MODEL" "$PROFILE" "$ROOT/before" "$ROOT/before/$engine-score.json" --budget 4600 --seed 20261218 --check
done
# Expected nonzero exit with copy/6 lost twice
python "$T/check_client_burst.py" "$ROOT/before" "$MODEL" bf16 "${opts[@]}" --budget-mib 4600 --seed 20261218 --single-profile
```

To regenerate the two diagnostic reports use source 675f457c, which
includes the score probe before the attention change. Build the
diagnostic worker with `python "$T/readout_margin.py" "$BIN" "$PROBE"`
in a fresh folder. In the disposable plugins/plain/plugin.json enable
bf16_single_copy and bf16_prefill_cache, set bf16_prefill_probe_tokens
to 256 and bf16_prefill_max_mib to 288. Run the first_choice commands
above against the before reports, with new output paths. Replace
`--check` with `--binary "$PROBE/bin/muxrt"` for the native worker or
omit it for vLLM. The score probe adds synchronous copies. vLLM
requests log probabilities for the candidate tokens. These diagnostic
runs only check ranking under the same model and schedule.
