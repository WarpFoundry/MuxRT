# Multi-model speculative decode qualification

All measurements use one RTX 5060 Ti (16 GiB), batch one and serial execution. The target checkpoint and its vocabulary are preserved. Optional low-bit overlays apply to draft projections. The goal is five times the fastest measured official decoder for **each** model and workload.

| Checkpoint and panel | Fastest measured official | Official tok/s | Fastest measured MuxRT | MuxRT tok/s | Ratio | Exact output vs official | 5× target tok/s |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [qwen3-4b/long](qwen3-4b/long/report.json) | sglang_dflash | 116.58 | muxrt_xpress | 116.92 | 1.003× | 38/64 | 582.90 |
| [qwen3-4b/short](qwen3-4b/short/report.json) | author_xpress | 220.81 | muxrt_xpress | 240.83 | 1.091× | 24/42 | 1104.03 |
| [qwen3-8b/long](qwen3-8b/long/report.json) | sglang_dflash | 101.73 | muxrt_tree | 106.30 | 1.045× | 28/64 | 508.63 |
| [qwen3-8b/short](qwen3-8b/short/report.json) | sglang_dflash | 141.63 | masked_11_all_siblings | 209.85 | 1.482× | 18/42 | 708.14 |
| [qwen35-08b/short](qwen35-08b/short/report.json) | sglang_width2 | 316.80 | resident_width3 | 345.98 | 1.092× | 33/48 | 1583.98 |

## Measurement

Every row selects its fastest measured official candidate and its highest-throughput MuxRT experiment on the same rendered token IDs. Selection on the measured panel is exploratory. The installed 320-token 8B DSpark package has a separate [deployment and replay receipt](../dspark-qwen3-8b-fp8/decode/branching/release/report.json). Longer-context and other draft configurations use their own manifests.

Qwen3 uses 14 short prompts repeated three times with a 64-token cap, and 32 different long prompts repeated twice with a 256-token cap. Both stop at EOS. The long panel has eight questions each from MMLU-Pro, MBPP, CMRC2018 and CrossWOZ. Qwen3.5 MTP uses 16 short prompts repeated three times with exactly 64 output tokens. Its distinct [long panel](../qualification/qwen35-08b/protocol.json) has 64 prompts rendered with the 0.8B chat template, two repetitions, a 256-token cap and natural stopping. Compare speeds within a row.

For each run, aggregate decode tok/s divides all output tokens after the first by the sum of their decode intervals. SGLang measures first to last streamed token, MuxRT measures the worker’s first-token boundary through the client receiving the response, and the author references use their synchronized decode timers. Full-request throughput, paired prompt bootstrap intervals, token IDs, and hashes of uncompressed trials are included alongside each report. SGLang uses unique cache namespaces checked for zero reused prompt tokens.

## References and output checks

The candidate references are SGLang 0.5.23 DFlash or native MTP, DeepSpec DSpark at its default and full-span thresholds, and the full-vocabulary upstream XPress CUDA graph where measured. The XPress source revision is `4718c90b5885dbdf83048c045431f47a834b4251`. Draft revisions are `48725d6394d97d966cebde6966e839381df76bea` (4B) and `278146509737924005a8e15d64787a32b27bb7ad` (8B). The MuxRT XPress runs use the checkpoint’s six refinement passes and its 512 draft candidates, except where an experiment explicitly overrides the recipe. The full target vocabulary verifies every proposal.

Exact output counts compare complete generated token sequences. A mismatch can occur when two greedy implementations resolve close target scores differently. The long Qwen3 panels include per-question answer checks and sandboxed MBPP execution. These small task samples and differing greedy sequences limit quality conclusions.

To replay the comparison, run `replays/benchmarks/dspark/decode_report.py` with the archived arm traces and one `--official-candidate` argument per upstream decoder. In the AxonMill checkout, `python -m evidence.dflash.xpress_reference` accepts the pinned upstream checkout, target, draft, frozen token panel and output path.
