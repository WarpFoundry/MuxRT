# Batched prefill on RTX 5060 Ti · 2026-12-29

MuxRT-only regression on the original nine-shard Qwen4 FP4-Local checkpoint.
All runs used the existing [AxonMill plan](../tier-a4-plan.json) with 24 rows,
5,186 device expert slots, FP8 KV and A4 routed prefill except at the last
layer. Decode uses A16 routed activations. No model files were regenerated.

## Execution changes

* [118c67e7](https://github.com/WarpFoundry/MuxRT/commit/118c67e7) copies router
  scores once per layer and chunk. The CPU still selects experts. The GPU
  executes up to 16 assignments per wave and reduces in the original
  per-token rank order. The worker flushes waves before an LRU replacement
  can invalidate a pending assignment. Only the last requested row goes
  through the final MLP and vocabulary projection. Every row updates state.
* [c58109bb](https://github.com/WarpFoundry/MuxRT/commit/c58109bb) shares each
  decoded projection weight across eight prompt rows. Attention, recurrent
  and residual projections use a fixed workspace shared across layers.
  Causal state updates remain ordered. Short tiles use independent row
  reductions in the same grid.

## Single-round comparison

[Replay](replay.sh) compares the first [recorded MuxRT round](../flare-local/muxrt.jsonl.gz)
with [expert waves](wave.jsonl.gz) and [waves plus tiles](tiled.jsonl.gz).
All nine prompts, 144 generated IDs and their reported log probabilities
matched at both steps. This is a regression check on random inputs.
It does not establish task accuracy. The numbers below are individual
first-token observations in milliseconds after two warmups per length.

| Prompt tokens | Previous | Waves and final readout | With tiled projections |
|---:|---:|---:|---:|
| 16 | 683.15 | 603.07 | 544.21 |
| 128 | 4,537.70 | 3,928.74 | 2,883.14 |
| 512 | 17,926.49 | 15,484.16 | 8,930.38 |

Run `bash replay.sh | cmp - service.json` here to check [the measurements](service.json).
[Binary hashes](binaries.sha256) identify the tested workers, client and host.
GPU identifiers in public traces use GPU-0.

## GPU activity

The [CUPTI arm](instrumented.jsonl.gz) ran separately and reproduced all
nine prompts, outputs and scores. For 512 prompt tokens the [device
window](device.json) contained 308,585 kernel launches, down from
[2,056,346](../a4-device.json) with the same 24-row plan. The first
activity to final logits copy spanned 9.008 s, including 5.757 s covered by
GPU activities. The trace does not identify the cause of the other 3.251 s.
H2D copies totaled 3,799,906,304 bytes and 0.244 s of activity.
[Kernel totals](kernels.tsv) list cumulative nanoseconds, launch count
and CUDA symbol in descending time order. Routed gate/up and down together
account for 2.793 s of the 5.512 s summed kernel time. The raw TSV SHA-256
is `de1f9482cd4879ff48d339f8d8ccfc744307191e3fdfe2a6b1af5607a9ec754a`.
See the [capture commands](../../../../benchmarks/decoder_panel/q4-speed/).
Use the current single-readout analyzer for this trace.

## Reproduction

Build the native host and [timing client](../../../../benchmarks/decoder_panel/q4-speed/)
and point HOST and CLIENT to those executables. Run from the repository root
with an empty WORK directory and the pinned CHECKPOINT.

```bash
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
bash "$e/verify-input.sh" "$CHECKPOINT"
bash extensions/mixed-moe/build.sh "$WORK/plugins" "$e/tier-a4-plan.json"
export MUXRT_LOCAL_STORAGE=reference MUXRT_MODEL_PLUGINS="$WORK/plugins"
"$HOST" import "$CHECKPOINT" "$WORK/deploy" --context-tokens 2048 --max-sessions 1
"$CLIENT" probe-muxrt 1 "$HOST" "$WORK/deploy" > "$WORK/round.jsonl"
bash "$e/verify-input.sh" "$CHECKPOINT"
```

## Five-round service results

With `probe-muxrt 5`, [45 requests](tile-five.jsonl.gz) reproduced all 720
output IDs and reported log probabilities from the [earlier MuxRT
service](../flare-local/muxrt.jsonl.gz). [Peak sampled worker VRAM](tile-resources.jsonl.gz)
remained 11,714 MiB. The [summary](tile-five.json) uses the original
[Flare measurements](../flare-local/) for context. They used different
sampling, speculation and cache settings. These independent runs cannot
establish parity.

| Input | Previous TTFT (ms) | Tiled TTFT (ms) | Previous decode (tok/s) | Tiled decode (tok/s) |
|---:|---:|---:|---:|---:|
| 16 | 683.15 | 424.09 | 25.60 | 28.04 |
| 128 | 4,539.24 | 2,529.10 | 26.36 | 26.18 |
| 512 | 17,831.80 | 9,257.20 | 23.91 | 23.61 |

TTFT is the median of five measured requests per length. Decode throughput
is 15 divided by the median interval in seconds from first to last ID.
Two warmups per length preceded each round. Long-prompt decode rates
decreased slightly. Individual timings vary across runs.

Run `bash check-five.sh tile` to verify all five rounds and recalculate the
summary. Use `probe-muxrt 5` in the reproduction command for this run.

[Idle intervals](gaps.tsv) are grouped by the activity immediately after
each gap. The columns are cumulative nanoseconds, count and either
a CUDA symbol or copy kind and size. Run `bash activity.sh < worker.tsv`
on the uncompressed trace to reproduce them. The 21 gaps before full
24-row input uploads total 2.402 s. The worker gathers sparse table rows
and token embeddings before these uploads. The timing alone cannot
distinguish storage, CPU scheduling and other host work.

The installed tiled worker passed [cancellation and reuse](cancel.jsonl)
and [scored resume](resume.json) at 16, 128, 512, 513 and 1,009 input
tokens. The [post-run identity check](verified.txt) covered 21 assets.
To repeat these checks from the repository root use

```bash
bash extensions/mixed-moe/check-cancel.sh "$HOST" "$WORK/deploy"
bash replays/benchmarks/decoder_panel/check-resume.sh "$HOST" "$WORK/deploy" --scores
```

## Sparse read-ahead experiment

Two additional five-round runs requested file pages for up to 64 already
selected lookup rows at a time. Every payload was still read through the
original checked positional reads. The [lookup check](lookup.json) covered
8,192 rows across 128 partitions. Both runs reproduced the same 720 IDs
and scores and passed the original checkpoint identity check. Both sampled
11,714 MiB of worker VRAM.

| Read-ahead | TTFT ms at 16 / 128 / 512 | Decode tok/s at 16 / 128 / 512 |
|---|---|---|
| [Off](tile-five.json) | 424 / 2,529 / 9,257 | 28.04 / 26.18 / 23.61 |
| [All grants](read-five.json) | 383 / 2,268 / 7,172 | 24.62 / 24.32 / 24.06 |
| [Multi-row grants only](multi-five.json) | 464 / 2,165 / 7,656 | 23.63 / 22.03 / 24.04 |

Long-input TTFT improved in both trials. Short-input decode rates were
lower even when one-row execution was unchanged. Runs were sequential,
with uncontrolled filesystem cache and concurrent host activity. This
does not isolate the cause of the decode variation. Read-ahead remains
experimental and is excluded from the default build.

Run `bash check-five.sh` here to check all three recorded runs. Files
ending in `-five.jsonl.gz` and `-resources.jsonl.gz` contain the corresponding
service and process samples. To reproduce the multi-row trial, apply
[the patch](readahead.patch.gz) to 9c851ba9 with `gzip -dc "$e/batched-prefill/readahead.patch.gz" | git apply`
before building. For the all-grants trial, change the condition
`count>1 && i%window==0` to `i%window==0` in lookup.hpp after applying it.
