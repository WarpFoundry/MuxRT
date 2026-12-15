# Ten active warps for 2,560-channel grouped RMSNorm

A private SM120 worker runs 320 threads per row instead of 512. Each
active thread still owns eight consecutive channels. In the final warp
reduction, lanes 10 through 15 in each half warp inject zero in place
of reading the six empty warps. The shuffle sequence and intermediate
rounding are unchanged. This affects grouped input and full BF16
post-attention normalization. The 256-thread striped kernel is untouched.

On RTX 5060 Ti the CUDA comparison matched all 200 cases byte for byte,
including the stored residual, normalized BF16 or packed E2M1 codes,
E4M3 scales and sentinel padding. There were five specializations, ten
row counts from 1 through 2,048, and four input scales.

## Time to first token

A denotes the 35cc5c58 deployment and B the private build. Each worker
ran one warmup and six measured passes over eight paired chat requests
and eight long single prompts. Values are medians of twelve per-pass
sums in milliseconds for each build and width. All returned first tokens
matched including warmup. Negative changes indicate less time.

| Precision | Order | Width | A ms | B ms | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 full | ABBA | 1 | 990.581 | 990.421 | -0.016% |
| BF16 full | ABBA | 2 | 416.132 | 416.3795 | +0.059% |
| NVFP4 | ABBA | 1 | 246.5085 | 246.187 | -0.130% |
| NVFP4 | ABBA | 2 | 115.0575 | 113.6475 | -1.225% |
| NVFP4 | BAAB | 1 | 246.3365 | 245.5845 | -0.305% |
| NVFP4 | BAAB | 2 | 114.445 | 113.8365 | -0.532% |

## NVFP4 serial generation

The [single-request panel](../README.md) ran once per worker in BA
order using the same unmodified checkpoint. Both matched all 2,048
tokens from the [deployed worker](../packed/README.md). Prompt, decode
and client rates were 20,594.20, 125.14 and 121.82 tokens/s for A and
20,600.20, 125.25 and 121.93 for B. All three changes were below 0.1%.
The small paired TTFT improvement merits a separate concurrent workload
test. Keep the existing deployment for now. Neither this panel nor the
CUDA equivalence test resolves the six quality misses.

## Replay

Use the CUDA 13 setup from the parent replay. Set CURRENT to the
deployed CLI, FULL to its full-reduction BF16 copy, and BF and FP to
the two Qwen3-4B checkpoint directories. The final command validates
the archived receipts.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
d=$(mktemp -d)
python3 "$T/ten_warps.py" "$CURRENT" "$d/candidate"
sh "$T/ten_warps.sh" "$d/candidate"
mkdir "$d/full"
cp -a "$d/candidate/bin" "$d/candidate/plugins" "$d/full/"
cp "$(dirname "$FULL")/../plugins/qk-norm/plugin.json" "$d/full/plugins/qk-norm/"
B="$d/candidate/bin/muxrt"
python3 "$T/tail_replay.py" "$BF" "$FULL" "$d/full/bin/muxrt" "$d/bf16-ab.json"
python3 "$T/tail_replay.py" "$FP" "$CURRENT" "$B" "$d/nvfp4-ab.json"
python3 "$T/tail_replay.py" "$FP" "$B" "$CURRENT" "$d/nvfp4-ba.json"
python3 "$T/prefill_slice.py" "$FP" "$B" "$d/candidate-serial.json" --serial --slice-ms 0
python3 "$T/prefill_slice.py" "$FP" "$CURRENT" "$d/short-serial.json" --serial --slice-ms 0
python3 "$T/check_ten_warps.py"
```
