# Reuse host routing buffers across layers

The worker adopts the queue change for bounded per-assignment storage
and improved first-step times on longer prompts. It preserves expert
acquisition order, token rank, coefficient rounding and the GPU dispatch.
The independent tile experiment stays out of production.

## Paired native measurements

[Pair by run number and prompt position](paired.json). First step is in
milliseconds, decode in tokens/s. Each pair of columns shows control and
queues. The paired change is the median of individual differences.

| Prompt | First step | Paired change | Faster | Decode |
|---|---:|---:|---:|---:|
| Changing 16 | 60.45 / 60.50 | −0.19 | 6/10 | 69.36 / 69.12 |
| Changing 128 | 201.79 / 200.96 | −0.65 | 7/10 | 67.11 / 67.14 |
| Changing 512 | 601.64 / 601.19 | −3.34 | 8/10 | 64.85 / 64.51 |
| Repeated 16 | 30.38 / 30.34 | +0.06 | 4/10 | 73.24 / 73.29 |
| Repeated 128 | 146.16 / 145.71 | −0.47 | 7/10 | 70.53 / 70.59 |
| Repeated 512 | 585.63 / 582.34 | −2.35 | 7/10 | 65.01 / 65.32 |
| Development subset | 489.63 / 481.37 | −9.31 | 34/48 | single token |

Short-input results were mixed. Changing 16- and 512-token requests lost
0.35% and 0.52% median decode throughput, respectively. Repeated requests
moved in the opposite direction. These runs do not establish a decode
improvement or parity with Flare.

## Experimental conditions

Five fresh processes ran in order tile1, base1, queues1, queues2, base2
on one RTX 5060 Ti. Each used the same original mixed FP4 checkpoint,
[execution plan](../input-cache/inputs.json) and [90 requests](../restore-counts/).
The worker streamed 1,080 full vocabulary rows to a digest per process.
All five digests matched the [original worker](../expert-retention/base.sha).
The device pool reported the same 14,892,503,200-byte high-water mark.
Host queue storage is outside that pool.

* **Tile** interleaves four-block channel tiles across consecutive expert
  groups for 224-job waves. In a single screen, changing prompts took
  61.61, 204.54 and 609.00 ms against 60.65, 201.88 and 600.07 in base1.
  Do not enable it on this evidence.
* **Queues** replaces one vector per expert with an array of head and tail
  indices and one next index per assignment. Each layer reuses the same
  host buffers for links, winners and weights. The single-token path skips
  linking. The [expert checks](experts.json) also exercise queue reuse,
  empty experts, skewed assignments, increasing and decreasing grants and
  the existing numerical checks across wave boundaries.

Native first-step clocks include CPU work. Subsequent throughput covers
the next 15 token intervals. These clocks exclude service transport.
The accuracy panel, device-only prefill and matched Flare service run
remain separate release requirements.

## Reproduction

Run `bash check.sh` to validate digests, per-run timings and paired results.
Set `CUDA_HOME` and run `bash replay.sh MODEL LAYOUT DEVELOPMENT.json` to
rebuild from cab93aa7 and replay on SM120a. The original measurements
used a 20 GiB process memory limit with swap disabled. Local timings vary.
