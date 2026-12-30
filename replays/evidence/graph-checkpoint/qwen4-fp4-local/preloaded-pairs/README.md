# Sharing routed inputs with preloaded experts on RTX 5060 Ti

With the same [first-route preload plan](../dynamic-preload/preload.json),
sharing BF16 reads between two output channels reduced median client
time to first token (TTFT) by 21 ms at 512 tokens. The [earlier demand
loading trial](../expert-pairs/) showed a GPU improvement but no stable
client gain. These runs measure the current preloaded configuration only.

## Service

Each cell lists base / pair, pooled over 20 measured requests per length
and worker. Paired comparisons match the process suffix, round and input.
The last column is the median of individual changes in TTFT, pair minus
base. This can differ from the difference between pooled medians.

| Tokens | Device prefill ms | TTFT ms | Decode tokens/s | Faster TTFT | Paired change ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 74.47 / 73.98 | 74.84 / 74.40 | 65.20 / 65.98 | 12/20 | −0.63 |
| 128 | 285.34 / 284.53 | 285.67 / 284.92 | 60.87 / 62.58 | 13/20 | −4.28 |
| 512 | 999.00 / 977.72 | 999.49 / 978.19 | 63.10 / 63.49 | 15/20 | −20.25 |

All samples are included. At 512 tokens, three process pairs favored the
change. Base3 had zero median physical reads and 903 ms median TTFT,
compared with 58.55 MiB and 982 ms for pair3. In the first pair, base1
had about twice the median I/O stall time of pair1. The filesystem cache
and background load were uncontrolled. Single-token decode did not take
the grouped path, so throughput differences cannot establish a decode gain.

## GPU traces

One separate CUPTI capture per worker. Entries show expert kernels / all
prefill kernels in milliseconds. Expert sums cover grouped_wave,
project_wave and swiglu, including shared activations.

| Worker | 16 tokens | 128 tokens | 512 tokens |
|---|---:|---:|---:|
| base | 24.01 / 44.09 | 116.71 / 222.19 | 425.32 / 869.26 |
| pair | 21.44 / 41.51 | 106.74 / 211.99 | 398.56 / 841.93 |
| packet | 21.83 / 41.91 | 108.80 / 214.14 | 405.22 / 848.84 |

Pair keeps independent FP32 sums for up to four jobs and two channels.
The low lane bit selects the channel and the next two bits select the
job. The original reduction order, slot mapping and storage types stay
unchanged. Packet also narrowed launch descriptors to one index per job
and one matrix descriptor per group and plane. It was slower at each
length, so it stopped after tracing. Its patch applies on top of pair.

## Reproduction

Use ed1f7e3c for base. Pair is the [prior candidate patch](../expert-pairs/candidate.patch.gz)
applied to that revision. Use the [recurrent worker protocol](../recurrent-columns/#reproduction)
with order base1, pair1, pair2, base2, pair3, base3, base4, pair4.
For each fresh process run five rounds of two warmups and one measured
request per length. Generate 16 tokens per request, concurrency one.
Keep the same 18 GiB memory and 512 MiB swap limits. Record GPU telemetry
and process pressure separately from timing. GPU identifiers are normalized.

Run `bash check.sh` here to validate the archived timings, pressure,
trace totals and answers. All 360 service requests and 27 traced requests
matched frozen IDs and scores. The scored resume test passed. Pair
matched all 768 A16 answers (245 and 248 correct), preserving the 20
misses against both [independent Flare passes](../gb206-replay/).
The model manifest passed before and after testing.

Repeat the [full vocabulary procedure](../expert-pairs/#reproduction)
with the preloaded descriptor and ed1f7e3c control tree. For 29 prompts
the two native workers produced identical bytes across 58 rows of 248,320
FP32 logits, 14,402,560 values in all. Temporary raw vectors were removed.
