# NVFP4 first-token sensitivity to FlashInfer Stream-K selection

The original [four-request comparison](../README.md) missed three
inventory items and gained one. Keep the original default vLLM
comparison and its failed quality gate. This diagnostic changes
scheduling and kernel selection to isolate a possible numerical cause.
It makes no throughput claim.

On the same RTX 5060 Ti, vLLM 0.35.0 used FlashInfer 0.7.6.post1 and
compressed-tensors Qwen3-4B NVFP4. Each call issues the original lookup
followed by a synthetic peer of repeated token 16 or 9707. A worker
receipt verifies that both prompts ran together in one dispatch.
The targets are lookup/25 and lookup/29 at 607 tokens and lookup/15
and lookup/31 at 895. There are 56 target and length combinations,
each tested with both fillers. Only the first generated token counts.

| Arm | Autotune | Stream-K allowed | First tokens differing from MuxRT solo /112 |
| --- | --- | --- | ---: |
| Control | on | yes | 70 |
| Restricted | on | no | 0 |
| Repeat | on | yes | 70 |
| Untuned | off | yes | 0 |

Control and repeat match token for token. Both 607-token targets
change at totals 640 → 641 and both 895-token targets at 896 → 897.
Changing only filler identity never changes the target token in these
trials. Restricting the available tactics removes all observed changes
on this sample. Stream-K can partition the reduction across thread
blocks, changing accumulation order. This test does not identify a
specific layer, establish an optimal rounding order or recover lost
answers in MuxRT.

During preliminary testing, FlashInfer replaced invalidated entries in
its local managed cache after changing the allowed tactics. Re-enabling
a tactic alone did not restore the previous selection. The four archived
runs instead start with an empty private cache for the control, then use
independent copies of that cache for all subsequent arms. The service
uses one process so enqueue timing cannot split the batch. New autotuning
can select different tactics. The offline audit checks these exact
observations.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
python "$T/check_four_groups.py" "$FP"
# In the vLLM environment, using a new output directory
python "$T/four_groups.py" "$FP" "$NEW_DIRECTORY"
```
