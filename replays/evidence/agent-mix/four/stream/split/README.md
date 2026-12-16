# Native NVFP4 down-projection reduction audit

The [projection intervention](../sites/README.md) implicated the MLP
down projection in the four diagnostic prompts. This separate native
experiment compares equal-sized contiguous K partitions. It does not
emulate a specific FlashInfer Stream-K kernel.

The private worker keeps the original Qwen3-4B NVFP4 weights, scale
bytes, prompt IDs, decoding path, BF16 KV and four-session setup.
During prefill it repacks the original 9728 input channels into
whole 64-channel scale tiles for each partial projection, including
the compact final layer. Each cuBLASLt call produces unscaled FP32
partials, summed in order and scaled once before BF16 conversion.
The diagnostic repeats the down projection after the normal packing
path and allocates additional scratch outside the deployment grant.
Its timings are unsuitable for product claims.

Each seed uses 16 groups of four with 64 greedy tokens, scoring up
to the first stop marker. All 256 prompts are distinct. Seeds share
templates and the last three are previous validation inputs. They
test transfer of a new arithmetic choice and are not a fresh blind
evaluation.

| Seed | Single | Four parts | Lost | Gained | First tokens changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 408024 | 31 | 41 | 2 | 12 | 16 |
| 2082451485 | 40 | 37 | 9 | 6 | 17 |
| 20261216 | 37 | 36 | 6 | 5 | 13 |
| 190731 | 38 | 38 | 5 | 5 | 23 |
| Total | 146 | 152 | 22 | 28 | 69 |

The single-part control matched all 16384 token IDs from the production
worker across the four panels. The first comparison uses the archived
new-a run from the readout audit. The remaining three production runs
are included here.

Four parts recovered lookup/29 and lookup/31 on the first panel,
missed lookup/25 and lost lookup/1 and lookup/13. Two parts scored
35/64 on that panel, gained six, lost two and missed all three
target items. Excluding the first panel, four parts scored 111/192
against 115/192 for a single span. Neither change meets per-item
retention. The production implementation remains unchanged.

## Replay

With the same 4-session binary as the parent readout audit, CUDA 13,
cuBLASLt 13 headers, nlohmann JSON and the local checkpoint, build
the private worker in a fresh directory. The checker validates the
archived evidence and exits nonzero on quality regression.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
python "$T/four_split.py" "$CLI" "$NEW_DIRECTORY" --model "$FP"
python "$T/check_four_split.py" "$FP"
```

## Terminal row reference

On the RTX 5060 Ti, a private worker captured lookup indices 15, 25,
29 and 31 from seeds 408024 and 2082451485 in solo prefill. The first
four were chosen for sensitivity, the other four for matching lengths.
All eight greedy first tokens matched the corresponding production
four-session replay. Two captures had identical bytes. This probe
preserves the live output and uses separate scratch for the partials.

For each of 36 layers, unpack the actual last row of E2M1 activations
and the checkpoint weights using their E4M3 block scales. Compute the
dot in FP64 and apply the production FP32 alpha. The BF16 target goes
through FP32 and rounds ties to even. Reconstructing the one-part
path from its FP32 output reproduced all 737,280 production BF16
values bit for bit. The [layer report](reference.json) records relative
L2 error over eight rows per layer, with medians across layers and
total counts of BF16 disagreements with the target.

| Parts | Median error before BF16 | Disagreements | Zero-based layers |
| --- | ---: | ---: | --- |
| 1 | 2.609e-8 | 7 | 1, 3 |
| 2 | 2.563e-8 | 0 | none |
| 4 | 2.568e-8 | 1 | 2 |

Rounding the reference to BF16 alone gives median relative error
0.165%. Replacing just the packed activation with the BF16 SwiGLU
value changes the projection by 8.10%. Substituting the local
Qwen3-4B BF16 down weights alone changes it by 8.36%. The latter
includes any checkpoint differences. These separate perturbations
cannot be added or interpreted as accuracy losses. Neither operand
substitution runs in the engine comparison.

Each probe starts from the same production state. Earlier prompt rows,
propagation of changed values into other layers and decode are outside
this measurement. Zero sampled discrepancies gives no guarantee of
answer retention. Keep the production path and evaluate complete
sequences before promoting any change.

Run after the split replay above with NumPy and the local BF16 model.
Capture in a new directory and keep raw model data outside the repository.

```sh
python "$T/down_oracle.py" "$CLI" "$CAPTURE" "$FP" "$NEW_DIRECTORY"
OPENBLAS_NUM_THREADS=4 python "$T/down_reference.py" "$CAPTURE" "$FP" "$BF"
```
