# Bounded upload trials on RTX 5060 Ti

The original nine shards passed the input check before and after the series.
Each worker used the same AxonMill 512-row plan and 2048-token context.
[Build the candidates](../../../../benchmarks/decoder_panel/upload-ring/),
then follow the [service procedure](../lookup-tiles/#reproduction) using
each generated plugin directory. The control is ca153457. The two repeats
reuse the first two binaries. Each row is one fresh service run with
five rounds and two warmups per input length per round. Columns show
median first-token latency in milliseconds and decode throughput in tokens/s.

| Run in order | 16 | 128 | 512 |
|---|---:|---:|---:|
| old5, control | 160.54 / 56.08 | 746.62 / 53.26 | 2429.42 / 47.07 |
| new5, always | 156.90 / 51.74 | 728.05 / 50.71 | 2317.29 / 44.98 |
| batch5, batchOnly | 166.65 / 46.53 | 842.38 / 47.16 | 2853.04 / 43.06 |
| oldRepeat, control | 160.68 / 52.05 | 797.51 / 52.41 | 2466.49 / 44.17 |
| ringRepeat, always | 155.35 / 55.39 | 729.70 / 56.00 | 2309.17 / 46.58 |

Always reduced 512-token TTFT by 4.6% and 6.4% in these sequential pairs.
Decode moved in opposite directions. Keep the default policy unchanged.
Each sampled process tree peaked at 14,274 MiB of GPU memory. The resource
summaries count incomplete observations under missing. GPU IDs are normalized.

Run ./check.sh to regenerate reports and compare all 225 replies including
warmups against the archived control. All 3,600 IDs and corresponding scores
match. Both candidates passed scored continuation at five lengths, including
513 and 1009 tokens. The frozen question panels were not repeated for these
experimental binaries. Flare numbers are historical diagnostics with draft
tokens and sampling enabled. This series cannot establish release parity.
