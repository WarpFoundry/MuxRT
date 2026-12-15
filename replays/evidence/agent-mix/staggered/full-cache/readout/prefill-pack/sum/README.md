# Down projection reduction and prefill budget stability

The historical diagnostic below used a PyTorch FP64 conversion through
FP32 before BF16. The [direct rounding replay](fixed/flow/recheck/README.md)
examines the resulting midpoint differences. Use the legacy flag below
to reproduce the historical reference column.

The private build permits cuBLASLt compute-type reductions for the
NVFP4 down projection only when there are more than two rows. The
heuristic still selects the implementation. This is permission to
partition the FP32 reduction, not a fixed number of partitions.
All other projections keep the deployed no-split preference. The
checkpoint, FP4 codes and scale convention, BF16 KV, workspace size,
decode kernels and greedy sampling settings are unchanged.

## Live activation comparison

The [projection observer](../live/README.md) sent the same packed
activations from eight 751-token requests to the production and
private down projections. We compared the unmodified trajectory
with decoded dot products on the 1,567 differing BF16 outputs. The
FP64 calculation with the shared alpha rounded to the private output
1,037 times and the production output 521 times. Nine matched neither.
These counts exclude positions where both agreed. We also replayed
each request with the differing down outputs written back. All eight
responses matched the standalone private build at the same row count.
No timing result uses this observer.

## Prefill budgets

We ran the 16 unique original and 32 independent inventory prompts
through a live service with no requested split, a 128-token limit,
then a 320-token limit, and reversed that order. Each response ends
at the first chat stop or 64 generated tokens. The verifier checks
the actual committed KV lengths and repeatability at each limit.

The production BF16 worker changed one answer, lookup/10. Its unsplit
and 128-token runs returned 681. At 320 it returned 118. Both miss
546, so the exact-match grade did not reveal this difference. Add
`--require-invariance` to the BF16 command to expose this failure.

Across limits the production NVFP4 build kept every response identical.
The private build changed 29 of 48 responses, 18 at the first token.
For lookup/2, the private build returned 214 without splitting and
614 at a limit of 320. The correct answer is 214. All six replays
of this item on the production NVFP4 build returned 614.

On the staggered original panel the private worker gained add/0 and
lost add/1. It solved five more independent short questions, but lost
lookup/6 and lookup/20. The original timing stream also diverged at
output index 34 on each of five repetitions. This worker is excluded
from the performance comparison and does not replace any control.

## Reproduction

Use the [parent environment](../README.md) and the CLI from ad115aa9.
The native commands require tokenizers. The separate observer uses
the vLLM environment for PyTorch and loading weights.

```sh
T=replays/benchmarks/native_stock
work=$(mktemp -d)
python3 "$T/chunk_invariance.py" "$BIN" "$BF" "$work/bf16.json"
python3 "$T/chunk_invariance.py" "$BIN" "$FP" "$work/base.json" --require-invariance
python3 "$T/down_reduction.py" "$BIN" "$work/trial"
trial="$work/trial/bin/muxrt"
python3 "$T/chunk_invariance.py" "$trial" "$FP" "$work/trial.json"
for task in timing quality holdout; do
  flags=()
  if [ "$task" != timing ]; then flags+=("--$task"); fi
  python3 "$T/prefill_slice.py" "$FP" "$trial" "$work/$task.json" --staggered --mixed --slice-ms 0 "${flags[@]}"
done
python3 "$T/live_projection.py" "$BIN" "$work/probe"
I="$work/trial/src/plugins/devices/cuda/native/include"
nvcc -std=c++17 -O3 -arch=sm_120f --default-stream per-thread -I"$I" -I"$MUXRT_CUBLAS_ROOT/include" --shared -Xcompiler -fPIC "$T/down_reduction.cu" -ldl -o "$work/down.so"
"$VLLM_PY" "$T/live_projection.py" "$work/probe/bin/muxrt" "$work/observer.json" --model "$FP" --legacy-rounding --down-library "$work/down.so"
python3 "$T/check_down_reduction.py" "$FP" --bf16 "$BF"
```

The archived projection observer was built before the aligned store
optimization. Both builds reproduced all eight unpatched responses.
The last command checks archived receipts. Append `--require-parity`
to reject the private candidate on any cross-budget, timing stream
or quality regression.

## BF16 workspace control

A separate private worker passed zero bytes to cuBLAS instead of the
usual 4 MiB. The buffer was still reserved. No memory savings are
claimed. This one change removed the lookup/10 disagreement. It
returned 681 for every limit and preserved all other answers. The
64 original staggered quality grades remained identical, with 28/32
short and 26/32 inventory successes. The staggered timing responses
matched default vLLM, while incoming throughput measured 5,228.96
instead of 5,314.23 tokens/s and ongoing generation measured 47.97
instead of 48.09 tokens/s in separate runs. The change does not
identify the particular internal cuBLAS algorithm. It has not been
enabled in production.

```sh
python3 "$T/down_reduction.py" "$BIN" "$work/zero" --zero-workspace
zero="$work/zero/bin/muxrt"
python3 "$T/chunk_invariance.py" "$zero" "$BF" "$work/zero.json" --require-invariance
python3 "$T/prefill_slice.py" "$BF" "$zero" "$work/bf16-timing.json" --staggered --mixed --slice-ms 0
python3 "$T/prefill_slice.py" "$BF" "$zero" "$work/bf16-quality.json" --staggered --mixed --slice-ms 0 --quality
python3 "$T/check_bf16_workspace.py" "$BF"
```
