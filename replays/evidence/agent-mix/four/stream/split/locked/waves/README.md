# Controlled two-wave NVFP4 dispatch

This is a numerical diagnostic on the same 256 raw prompts as the
[fixed and traced replays](../README.md). It does not measure service
rates. Use Qwen3-4B-NVFP4 on the RTX 5060 Ti, vLLM 0.35.0, four slots,
BF16 KV, no prefix reuse or speculation and 64 greedy output tokens.
The native comparison uses the [interleaved worker](../../../../stripes/README.md).

For each burst in the same order, submit four requests together. Then
repeat with one, two and three requests submitted first. Run exactly
one engine step before enqueueing the remaining prompts. The recorded
dispatches must match every prompt length and every subsequent decode
assignment, including the shorter final batch. Match replies by input
token IDs. Score exact normalized text until the first end marker.

Repeat in two isolated processes with private copies of the earlier
tuned cache. Only the nine MLP down entries from the
[projection experiment](../../../sites/README.md) change between arms.
The runner checks that execution leaves all 64 cached choices intact.
The alternate cache is a diagnostic control and cannot replace stock
measurements. Each width reuses the same 256 prompts.

## Observations

The table compares each schedule with the intact four-request burst
in its own arm. Streams include tokens after EOS. Answers stop at the
first end marker. A lost item and a gained item never cancel in the
retention check.

| Cache | First wave | Correct | First tokens changed | Streams changed | Answers changed | Lost | Gained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned | 4 | 146 | 0 | 0 | 0 | 0 | 0 |
| Tuned | 1 | 146 | 0 | 0 | 0 | 0 | 0 |
| Tuned | 2 | 146 | 33 | 187 | 64 | 10 | 10 |
| Tuned | 3 | 146 | 7 | 99 | 28 | 3 | 3 |
| Alternate down | 4 | 146 | 0 | 0 | 0 | 0 | 0 |
| Alternate down | 1 | 146 | 0 | 0 | 0 | 0 | 0 |
| Alternate down | 2 | 146 | 0 | 67 | 12 | 0 | 0 |
| Alternate down | 3 | 146 | 0 | 65 | 12 | 0 | 0 |

Under the tuned choices, 135 prompts passed every schedule and 157
passed at least one. Of the 26 item status changes across comparisons,
25 diverged at the first token. The remaining case was add/1 at the
second token on seed 408024 with two requests in the first wave.
MuxRT retained the 135 common successes and matched the intact burst's
146 successes. Eleven other items passed in some controlled schedules.
The union is a diagnostic across schedules. No single run scored 157.

For each of the 64 previously traced asynchronous bursts, select the
recorded first width and compare all four complete token streams.
The tuned replay reproduced all 16384 IDs. For the untraced historical
runs, 122 of 128 bursts match some complete controlled burst, with
only 50 identifying a unique width. Six cannot be explained by this
two-wave test. Every historical correct answer occurred in at least
one controlled width, including the four historical successes missing
from MuxRT. This does not recover the actual unrecorded dispatches.

The down-only intervention eliminates changes in correctness on this
test, while some incorrect text still changes. It leaves the same
146 successes as MuxRT and the fixed stock control. No production
algorithm or reference results were replaced. The separate asynchronous
per-item retention check still fails.

## Reproduction

Run from the repository root in the vLLM environment. Use the cache
directories from four_groups.py and a fresh output directory. Gzip
the two JSON files alongside this document in a scratch checkout to
audit new runs. The offline checker pins the original cache choices
and the archived four-wide token streams.

```sh
T=replays/benchmarks/native_stock
python "$T/four_locked.py" "$FP" "$PREVIOUS_GROUPS_DIR" "$OUT" --waves
python "$T/check_four_waves.py" "$FP"
```
