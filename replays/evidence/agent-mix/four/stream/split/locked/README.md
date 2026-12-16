# Dispatch geometry and full NVFP4 generations

Replay the same 256 prompts in 64 bursts from the [split audit](../README.md).
Keep the four-slot settings, Qwen3-4B-NVFP4 checkpoint, greedy 64-token
budget, BF16 KV and device. Score exact answers through the first end
marker. Independent comparisons use vLLM 0.35.0 in three modes.

* Stock submits each burst asynchronously. See the parent stock archives.
* Traced adds host-side assignment records and collects them after each
  burst. The engine can start prefill before every prompt has arrived.
  This is a separate run. It cannot recover historical assignments.
* Fixed uses the synchronous API with one process. Verify all four
  prompts enter one prefill dispatch followed by 63 four-way decode
  steps. Repeat with only the nine MLP down tactic changes from the
  [projection audit](../../sites/README.md), applied in reverse.
  Each arm starts from a private copy of the tuned cache. The checker
  compares all 64 FP4 GEMM entries. Cache entries need not be exercised
  at every shape.

The fixed bursts have 1155 or 1745 prefill rows. Both fixed arms produced
identical 16384 token IDs. All 256 first tokens and all 146 successful
items matched the production MuxRT runs. The normalized answer strings
differed on 26 failures. MuxRT may internally split its own prefill.
The fixed geometry applies only to the two vLLM arms.

The untraced asynchronous run scored 145. Relative to fixed, it changed
nine first tokens and 23 answers, lost three correct items and gained
two. This leaves the asynchronous retention requirement open. None of
these instrumented runs establish a speed advantage.

## Asynchronous dispatch records

For the traced run, the second dispatch includes a decode row for each
request started by the first. Check all prompt lengths in submission
order and the number of live decodes at every step. Count differences
from the fixed tuned run.

| First prompt rows | Next rows including decode | Bursts | First tokens | Answers |
| ---: | ---: | ---: | ---: | ---: |
| 52 | 1104 | 1 | 0 | 0 |
| 515 | 642 | 8 | 4 | 6 |
| 548 | 610 | 10 | 0 | 0 |
| 1155 | none | 13 | 0 | 0 |
| 61 | 1685 | 3 | 0 | 0 |
| 812 | 935 | 8 | 5 | 13 |
| 850 | 898 | 5 | 2 | 7 |
| 1745 | none | 16 | 0 | 0 |

The 29 intact bursts retained all 116 normalized answers. All 26 answer
changes and all nine correctness changes occurred in split bursts.
The traced run scored 147, gaining five items and losing four relative
to fixed. The new correct add/1 and lookup/29 on 408024 also appeared
in the untraced run. Scheduling was observed rather than randomly
assigned. Other runtime differences remain possible. The traces do
not establish that switching a particular kernel repairs either item.

## Reproduction

Use the vLLM environment, previous four_groups.py directory, local
checkpoint and fresh absolute output path. Keep the cache private.
Archive each JSON with gzip alongside this file in a scratch checkout
before checking. New asynchronous assignments may differ.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
python "$T/four_locked.py" "$FP" "$PREVIOUS_GROUPS_DIR" "$OUT"
cp -r "$PREVIOUS_GROUPS_DIR/cache-control" "$OUT/async-cache"
export FLASHINFER_AUTOTUNE_CACHE_DIR="$OUT/async-cache"
for seed in 408024 2082451485 20261216 190731; do
    python "$T/staggered_vllm.py" "$FP" "$OUT/$seed-traced.json" --four --quality-seed "$seed" --dispatch
done
python "$T/check_four_locked.py" "$FP"
```
