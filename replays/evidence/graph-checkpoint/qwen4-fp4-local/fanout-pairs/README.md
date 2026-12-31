# Uniform worker vs Flare on GB206

This replay compares the [grouped worker](../matrix-fanout/) at 74e0e9ff with the [verified local Flare 0.7.8 deployment](../gb206-replay/). The original checkpoint, packed formats, expert count, KV format and context are unchanged. The worker remains opt-in. The development run still misses eight questions correct in both Flare passes. The [input reciprocal check](../fused-scales/) still fails on 30,720 stored entries.

## Common 22 GiB host limit

**The 512-token timing gate failed with enough host memory for the reference pool.** All ten reference launches allocated the full 16.88 GiB. Compared with Flare, MuxRT took 4.88% longer for device prefill and 2.23% longer for the first token at 512 tokens. The two shorter prompts and all decode medians met the timing thresholds in this run.

| Prompt tokens | Device prefill ms | Client TTFT ms | Decode tokens/s |
|---:|---:|---:|---:|
| 16 | 65.43 / 111.23 | 70.19 / 108.63 | 57.43 / 51.30 |
| 128 | 134.75 / 155.11 | 128.40 / 152.63 | 61.22 / 55.84 |
| 512 | 290.66 / 277.14 | 289.23 / 282.92 | 54.73 / 43.46 |

Each cell gives MuxRT / Flare. This second series used the same binaries, checkpoint and schedule as the 20 GiB series below. Only the common scope limit was increased. The two series ran consecutively. Startup and system conditions can vary. Some host compilation overlapped the second traced series. Keep the [untraced service report](full/pairs/report.json) separate from the [device report](full/device/prefill.json).

Ten of 15 measured service pairs differed in their continuations. All MuxRT IDs and log probabilities matched the pinned MuxRT service in both runs. Sampled peaks for the measured service intervals were 18.42 / 18.73 GiB RSS and 13.94 / 15.11 GiB VRAM with zero sampled process swap. The original manifest passed before and after the experiment.

At 512 tokens the median time covered by GPU kernels during the 15 decode intervals was 238.83 / 180.11 ms. Recorded idle time was 16.17 / 85.18 ms. The [per-request rows](full/activity.tsv) show both quantities and transfer volumes. These medians are computed separately. Device activity alone does not determine service throughput.

## Common 20 GiB host limit

Both services ran under the same host memory limit with swap disabled for the test scope. The GPU was one RTX 5060 Ti with 16 GiB. Each cell gives MuxRT / Flare medians. The service client measured first token and the next 15 intervals in one run. Device spans use separate CUPTI runs. Each run alternated five fresh-process pairs, with two warmups per length before each measured request. The first service alternated by round.

| Prompt tokens | Device prefill ms | Client TTFT ms | Decode tokens/s |
|---:|---:|---:|---:|
| 16 | 68.73 / 123.10 | 65.83 / 121.84 | 60.13 / 59.01 |
| 128 | 129.20 / 179.61 | 126.18 / 171.80 | 61.25 / 57.69 |
| 512 | 293.88 / 313.70 | 291.43 / 308.35 | 59.01 / 53.32 |

All nine timing medians favored MuxRT within this scope. Flare allocated 16.29 GiB for 16.88 GiB of host extents in the [service run](data/pairs/startup.txt) and 16.05–16.25 GiB in the [device run](data/device/startup.txt). The earlier GB206 run had a 16.88 GiB pool. Memory availability can affect offload work. Treat these as conditional results. Sampled service peaks during measurement were 18.42 / 18.15 GiB RSS and 13.94 / 15.11 GiB VRAM with zero sampled process swap.

At 512 tokens Flare ranged from 39.68 to 80.99 tokens/s and MuxRT from 53.86 to 59.70. Output IDs differed across engines on 12 of 15 timed requests. All MuxRT IDs and log probabilities in both runs matched the installed reference across all warmups and measured prompts.

The [activity breakdown](data/activity.tsv) counts time with any GPU kernel active once, including wait kernels. Other busy time includes recorded copies and memory operations outside that union. Idle time is the remainder of the observed window. It does not identify a specific cause. The 512-token decode window had median kernel coverage of 238.77 ms in MuxRT and 182.47 ms in Flare. Flare had higher median idle time (112.06 vs 23.71 ms). A favorable end-to-end median here does not establish faster device computation.

## Verification

See [reproduction steps](reproduce.md) and the raw [client](data/pairs/report.json) and [device](data/device/prefill.json) reports. Run `bash check.sh /path/to/q4-speed data` to recheck the 20 GiB archive and substitute `full` for `data` to recheck the 22 GiB archive.

## Observed expert paths

[20 GiB](data/routes.tsv) and [22 GiB](full/routes.tsv) showed identical launch sequences at the level checked here. For each measured request, the [route validator](routes.awk) segments phases by the scored output copies and checks their order against the client's device windows. It checks 40 MuxRT ranking and reduction pairs during prefill and another 40 per subsequent output. The first 39 layers used 8 pairs of 16-job gate/up and down waves for 16 tokens, 5 pairs of up to 224 jobs for 128 tokens and 19 pairs of up to 224 jobs for 512 tokens, per layer. The final row and every decode layer used one pair of short waves. The [worker source](../../../../../extensions/mixed-moe/experts.cuh) selects these matrix waves only for BF16 expert inputs.

Flare executed 79 ordered gather, W4A16 fused and top-eight sum groups before the first output and 40 before each of the following 15. The last prefill group corresponds to the terminal layer under the [pinned graph structure](../gb206-replay/operands.md). Neither engine showed its packed A4 activation path. Kernel names and counts cannot distinguish graphs with identical launch sequences or prove runtime operand addresses, reciprocal values or rounding equivalence.

Removing or substituting the first gate/up or fused call, or replacing it with a packed A4 quantizer, failed validation for both engines in copies of the first 16-token trace. The raw traces remain unchanged.
