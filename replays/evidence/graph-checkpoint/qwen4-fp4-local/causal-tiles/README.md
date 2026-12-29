# Parallel causal queries on RTX 5060 Ti

[Worker dba87023](https://github.com/WarpFoundry/MuxRT/commit/dba87023)
uses the [24-row compact plan](../compact-residency/plan.json). Each
full-attention tile rotates up to eight rows and writes the corresponding
keys and values before launching queries together. Row i reads only the
prefix through its own position. The summation order within a head stays
the same. This scheduling change leaves the original weight bytes, KV
precision, recurrent layers and router unchanged.

## Five service rounds

Each cell gives median client TTFT in ms and decode tokens/s over 15
steps. Two warmups per length precede each measured round.

| Worker | 16 input tokens | 128 input tokens | 512 input tokens |
|---|---:|---:|---:|
| [Serial queries](../device-routing/single-five.json) | 223.40 / 49.34 | 1,105.58 / 49.44 | 4,288.09 / 42.34 |
| [Parallel queries](causal-five.json) | 190.34 / 47.78 | 1,050.14 / 49.27 | 3,759.78 / 42.59 |
| [Flare diagnostic](../flare-local/) | 91.01 / 61.91 | 207.02 / 58.50 | 286.98 / 63.52 |

The median sums of prefill stream intervals were 189.95, 1,049.11 and
3,750.50 ms. All 45 requests matched the serial worker on all 720 generated
IDs and scores. The short and medium decode medians decreased. Flare uses
different speculation, sampling and cache settings. None of the rows
constitutes a matched release result.

## Checks

Use the [native reproduction procedure](../batched-prefill/#reproduction)
with the compact plan. Run `bash extensions/mixed-moe/check-kv.sh` for a
[byte comparison](kv.txt) of tiled and single queries over both KV formats,
covering 1–8 rows ending at position 65. The [stream replay](causal-stream.json)
also matched the serial build. Run `bash check.sh` here to verify the
compressed captures and recompute the prefill medians.

One separate [traced round](traced.jsonl.gz) used the same inputs and
returned the same IDs and scores. For 512 tokens the [kernel table](kernels.tsv)
contains 640 attention launches totaling 133 ms. The [earlier wide
trace](../placement-trials/broad-kernels.tsv) recorded 5,120 launches
totaling 595 ms with a different grant size. These durations do not
measure the full client benefit. [This trace](device.json) also includes
2,016 ms idle. Only uninstrumented runs contribute to the table.

## Frozen panels

[Both full runs](accuracy.json) reproduced the previous response hashes.
Development scored 246/384, holdout 247/384. Flare's reported raw top
choices were correct on 239 and 248 items respectively. They include
18 and 19 items missed by MuxRT. These are diagnostics of the signed
sampling profile. The per-question requirement remains open.

After generation, the original file digests still matched the [input
record](../device-routing/verified.txt). The [question scripts](../../../benchmarks/decoder_panel/questions/)
recompute the comparison from local answers. Only hashes and summary
counts are included here. The offline check verifies their consistency.
