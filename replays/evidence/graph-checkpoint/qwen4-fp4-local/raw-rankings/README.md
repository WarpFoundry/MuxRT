# Where the raw winners diverge

The [installed worker](binaries.sha256) from 7c1b8972 generated one greedy
token and five raw candidates for every question on the two frozen panels.
It used the [512-row plan](../placement-trials/broad-plan.json), E4M3 KV,
FP32 recurrent state and NVFP4 routed prefill except at the final layer.
The [signed Flare probe](../flare-local/) reports five raw alternatives
under a sampling profile. The comparison uses the highest reported score
with the lower ID breaking ties. This is a diagnostic, not a matched
greedy quality or performance result.

| Split | Same winner | MuxRT correct | Flare raw correct | Flare only | MuxRT only |
|---|---:|---:|---:|---:|---:|
| [Development](questions-summary.json) | 312 | 246 | 239 | 18 | 25 |
| [Holdout](holdout-summary.json) | 315 | 247 | 248 | 19 | 18 |

## Rank of the answer on Flare-only successes

| Split | Second | Third | Fourth | Fifth | Outside five |
|---|---:|---:|---:|---:|---:|
| Development | 11 | 3 | 0 | 0 | 4 |
| Holdout | 13 | 4 | 0 | 1 | 1 |

Neither engine reported a tie for first on any of the 37 losses.
The median MuxRT gap between first and second on those subsets was
0.326 and 0.289 natural log units respectively. On 757 of 768 questions
Flare's top-two gap was an exact multiple of 0.125. None of MuxRT's
gaps met that condition. This observation alone cannot locate a rounding
step or establish which layer first diverged.

The [development](questions-control.json) and [holdout](holdout-control.json)
comparisons also use the earlier BF16 KV and W4A16 activation control.
That worker answered 19 of these 37 questions correctly, but missed 20
other Flare-correct answers that this worker got right. Both missed 18.
The old control changed several execution details together. It cannot
isolate an individual precision effect. No per-question plan selection
was used.

## Reproduction

Follow the [installed service procedure](../lookup-tiles/#reproduction)
then the [top-five capture and comparison](../../../../benchmarks/decoder_panel/questions/#compare-five-raw-candidates)
for each split. Run check-top-five.sh with the same arguments as
compare-top-five.sh for malformed-input checks. The local captures
passed these checks. Raw question records stay private. The public
check.sh validates aggregate counts and links the response hashes to
the previously archived runs. It cannot reconstruct private rankings.

After dropping the extra candidate lists the complete response files
matched the archived worker byte for byte. Five scored continuation
lengths also matched. The [ordinary timing replay](scores5.json) requested
only the selected score, and 720 positions matched the prior IDs and
scores. Its 512-token TTFT was 2,808 ms and decode throughput was 34.53
tokens/s. The earlier runs were faster. No simultaneous control established
a cause for the difference. The model files passed digest verification
before and after the series. Peak sampled GPU usage reached 14,274 MiB.
