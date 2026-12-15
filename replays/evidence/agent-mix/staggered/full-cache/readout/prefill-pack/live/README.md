# Live NVFP4 projection replay

The historical diagnostic below used a PyTorch FP64 conversion through
FP32 before BF16. The [direct rounding replay](../sum/fixed/flow/recheck/README.md)
examines the resulting midpoint differences. Use the legacy flag below
to reproduce the historical reference column.

Of the 32 independent inventory requests, all four first-token
disagreements between the [deployed worker](../README.md) and fresh
default vLLM had 751 input tokens. We tested all eight requests of
this length. This is a diagnostic selected after observing the errors.

## Method

A temporary worker submits each prompt alone. It sends the exact packed
activation and native BF16 result for each of 144 prefill projections to
a local observer. The observer runs FlashInfer CUTLASS with those bytes
and the same checkpoint weights and scales. For every difference it logs
the flat output index, native and external BF16 words, and a diagnostic
BF16 result from a decoded FP64 dot product using the shared FP32 alpha.
Only the requested external words are written back. Each successive
projection uses the actual activation produced after earlier changes.
Decode always uses native kernels. The replay ends at the first chat
stop or 64 tokens. These runs include extra processes, synchronization
and copies and have no use for timing.

The installed FlashInfer 0.7.6.post1 implementation selects the tactic
by index in `data/csrc/fp4_gemm_cutlass.cu`. In the Linux SM120
`getConfigs` list from
`data/include/flashinfer/gemm/fp4_gemm_cutlass_template_sm120.h`,
19 and 17 have the same 128 by 128 tile and operand order. Tactic 19
uses Stream-K and 17 uses the default data-parallel scheduler. We
changed only the down projection's 768-row entry in a private copy
of the managed cache. Every trial checks all 144 managed lookups.
The indices are local to this implementation and environment.

## Results on RTX 5060 Ti

Across eight unmodified trajectories there were 1,583 different BF16
down outputs and 18 different attention output values. QKV and gate/up
matched. The FP64 calculation rounded to the external word in 1,055
cases and the native word in 537. Nine matched neither. Using tactic
17 eliminated all 1,583 down differences and left the 18 attention
differences. No tactic 17 intervention changed any answer.

| Item | Expected | Native | Attention only | Down only | Both | Fresh default vLLM |
|---|---|---|---|---|---|---|
| lookup/2 | 214 | 614 | 614 | 214 | 214 | 214 |
| lookup/6 | 123 | 123 | 123 | 58 | 58 | 58 |
| lookup/10 | 546 | 255 | 255 | 118 | 681 | 681 |

All four installed-cache arms and fresh default vLLM scored 2/8.
Attention alone preserved all responses. Substituting both projections
changed seven responses and reproduced all eight vLLM first tokens.
Seven responses matched through the first stop. On lookup/30 the
combined trial continued after 51, while vLLM stopped. Both missed 026.
This comparison pairs single-request interventions with archived
staggered outputs. It does not establish identical full execution.
The installed worker and all acceptance controls remain unchanged.

## Reproduction

Use the NVFP4 checkpoint, CLI and CUDA environment from the parent
replay. The observer requires the local vLLM 0.35.0 environment. Use
a short temporary directory for the local socket. The last command
checks the archived receipts on CPU with tokenizers installed.

```sh
T=replays/benchmarks/native_stock
work=$(mktemp -d)
python3 "$T/live_projection.py" "$BIN" "$work/probe"
"$VLLM_PY" "$T/live_projection.py" "$work/probe/bin/muxrt" "$work/panel.json" --model "$FP" --legacy-rounding
python3 "$T/live_tactic.py" "$HOME/.cache/flashinfer/autotune/v2/f83631c85a9f5786" "$work/dp" > "$work/change.json"
FLASHINFER_AUTOTUNE_CACHE_DIR="$work/dp" "$VLLM_PY" "$T/live_projection.py" "$work/probe/bin/muxrt" "$work/static.json" --model "$FP" --legacy-rounding
python3 "$T/check_live_projection.py" "$FP"
```
