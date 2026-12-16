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
