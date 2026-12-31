# Exchanging provisional expert slots

Only the opt-in uniform worker changes. In the preloaded first-route policy, a host expert may displace an unused provisional GPU expert. A single exchange kernel now swaps the packed byte vectors directly when the host image is pinned, device-addressable and aligned. The current CUDA stream finishes before ownership changes, so neither the host nor the independent restore stream sees an incomplete image. Pageable or unmapped images keep the previous staging path. The expert cache owns both images and the replacement order. There is no additional permanent buffer and no write to the model files.

## Correctness

The [native replay](native.jsonl.gz) used the same installed descriptor and the same 471 requests as the [previous schedule](../matrix-fanout/). Every non-timing field matched, including 720 speed outputs and 384 development predictions. All 39,482,880 FP32 scores passed recomputation across 42 histories. Development remained at 247/384 with eight misses common to both Flare runs. The holdout stayed sealed for this candidate. The original input manifest passed again after replay.

The [development comparison](retention.json) counts each question once. MuxRT scored 247/384 and Flare scored 247 and 240. MuxRT missed 15 and 12 correct answers respectively. Eight overlap, leaving 19 distinct losses among 257 questions answered correctly by at least one Flare pass. Nine MuxRT-only correct answers offset some losses in the total score. Both individual comparisons fail the per-question requirement.

Use `bash extensions/mixed-moe/check-experts.sh --uniform-promotions "$MODEL" "$LAYOUT"` from the repository root. The test checks promotion of a previously displaced expert, then reads the packed bytes and projection metadata in both directions through two replaceable slots. It covers zero, two and four pinned slots out of four. Reproduce the direct run with the [uniform instructions](../matrix-history/#reproduction). The timing requests came first, followed by the history checks and development set. The native and installed hashes are separate.

## Installed comparison with the full host pool

All nine timing medians favored MuxRT in this series. The two 512-token latency margins were below 1%. This is one diagnostic run. Accuracy and scale equivalence remain unresolved.

Each cell gives MuxRT / local Flare 0.7.8. Both used the original Qwen4 FP4-Local checkpoint on one RTX 5060 Ti, the same 22 GiB host memory limit with swap disabled for the test scope, context 2048, one greedy stream, no drafts and no prefix reuse. All reference processes allocated the full 16.88 GiB host pool. Each fresh process ran two warmups and one timed request per length. Five pairs alternated order. GPU activity and service latency were captured in separate series.

| Input tokens | Device prefill ms | Client TTFT ms | Next 15 tokens/s |
|---:|---:|---:|---:|
| 16 | 50.40 / 114.06 | 50.20 / 104.65 | 61.60 / 42.32 |
| 128 | 116.65 / 158.43 | 111.65 / 154.69 | 61.79 / 55.98 |
| 512 | 283.54 / 285.13 | 283.96 / 284.81 | 59.07 / 43.50 |

[Service](trial/pairs/report.json) and [device](trial/device/prefill.json) reports include every measured sample in their companion archives. Ten of 15 measured service prompts produced different continuations across engines. Peak sampled RSS was 18.47 / 18.73 GiB, device memory 13.94 / 15.11 GiB, with zero sampled process swap. All MuxRT IDs and log probabilities matched the prior installed build in both series. The [route check](trial/routes.tsv) found the expected ordered BF16-input wave and W4A16 launch families. This does not resolve the [calibration discrepancy](../fused-scales/).

All 15 MuxRT service requests reached the first token sooner than in the [preceding 22 GiB series](../fanout-pairs/). The runs were sequential. At 512 tokens MuxRT device prefill fell from 290.66 to 283.54 ms while Flare rose from 277.14 to 285.13 ms. The change in relative ranking includes both effects. MuxRT was slower than Flare on the fifth 512-token device pair.

The [exchange records](exchanges.tsv) match 534 provisional replacements across the 15 measured prompts in each build. The mapped path removed exactly one explicit slot upload and download per replacement. The kernel still transfers the data. The D2H column excludes host staging, return uploads and CPU waits. Direct comparison of D2H event duration with exchange kernel duration would miss those costs.

## Replay

Follow the [paired procedure](../fanout-pairs/reproduce.md) using the worker at `46b762a5` and the 22 GiB limit. Append `promotion` after the reference configuration directory in the run.sh invocation to select the pinned binaries in this directory. Check the archived measurements with `bash check.sh /path/to/q4-speed`. Without a client argument it checks only the native replay. The full check verifies historical and current MuxRT predictions, the paired schedule, resource windows, device events, route sequences and promotion counts. The development oracle and benchmark inputs are unchanged.
