# Causal span attention on RTX 5060 Ti 16 GB

Worker 39c01c9e skips fully masked pages in the newest 128-key span.
Both Qwen3-4B paths use BF16 KV. The worker grew by 188 KiB. Resident
reservations stayed at 11,293 MiB for BF16 and 5,728 MiB for NVFP4.

## Isolated change

The CUDA replay compared BF16 output bits against 19217099 on shuffled
pages in 1,162 cases. All matched. Each timing.txt row gives two lengths,
a starting offset and the old and new median CUDA times in ms for 36
launches over 11 measured passes. Savings ranged from 4.61% to 22.92%.

For warm BF16 first-token latency we ran old, new, new, old in separate
processes. Each process ran seven passes and discarded the first.
The median sum across eight chat pairs fell from 418.23 to 416.96 ms
(0.30%). Across eight long single prompts it fell from 1003.60 to
1001.78 ms (0.18%). All first tokens matched the controls. These small
whole-engine differences can be sensitive to timing noise.

## Paired throughput and quality

The rc40 host with the new worker ran BF16 first, then NVFP4. Each row
uses its own [archived vLLM 0.35.0 control with FlashInfer available](../recipe-pairs/README.md)
on the same GPU with matching checkpoint hashes and token IDs, 288 MiB
BF16 KV, 16-token pages, no pruning, prefix reuse or speculative decoding.
Attention used FlashAttention. Rates are tokens/s over eight chat pairs generating 64 greedy tokens each,
reported as medians of three trials. Gains include earlier optimizations.

| Precision | MuxRT prefill | vLLM prefill | Gain | MuxRT decode | vLLM decode | Gain |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 5588.80 | 5435.62 | 2.82% | 105.79 | 96.41 | 9.73% |
| NVFP4 | 19257.95 | 15025.55 | 28.17% | 251.33 | 229.38 | 9.57% |

Both engines produced identical answers within each precision on the
384 MMLU-Pro choices and 32 short answers. BF16 scored 137 and 28,
NVFP4 scored 132 and 24. The quantized checkpoint lost accuracy on
these panels relative to BF16.

## Reproduction

Run from the repository root with local checkpoint directories and
the frozen BF16 choice panel. Use a Python environment with tokenizers
and numpy. The final command audits the committed measurements.

```bash
INC=src/plugins/devices/cuda/native/include
T=replays/benchmarks/native_stock
work=$(mktemp -d)
git show 19217099:"$INC/muxrt/bf16_span.cuh" > "$work/prior.cuh"
nvcc -std=c++17 -arch=sm_120 -O3 -I"$work" -I"$INC" -I"$INC/muxrt" "$T/span_tiles.cu" -o "$work/span"
"$work/span"
python3 "$T/tail_replay.py" "$BF" "$BASE_BIN" "$NEW_BIN" "$work/tails.json"
python3 "$T/check_span_tiles.py" "$BF" "$FP" "$PANEL"
```
