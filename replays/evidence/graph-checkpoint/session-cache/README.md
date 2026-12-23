# Session cache policy on one RTX 5060 Ti

2026-12-22. MuxRT 6e7178bb and d5b1c1b4, AxonMill 44c2f25. The CUDA
worker gives a contiguous, single-session decoder arena a persisting L2
access hint when the entire arena fits the device limits. The hint covers
scratch and history. Allocation, KV layout and model arithmetic stay fixed.
A released arena loses its stream window. The adapter restores the prior
context cache limit at teardown. Routed and multi-session graphs skip it.

The device reports 32 MiB L2, a 20 MiB persisting limit and a 128 MiB
access window. SmolLM2-135M-Instruct uses an 18 MiB session reservation.
Qwen3-0.6B uses 79 MiB and exercises the bypass. The following times
are pooled medians in milliseconds, control / candidate. Each cell
includes four processes per worker with eight samples each.

| Checkpoint | Prompt | First token | Next 15 tokens | Decode speedup | Peak MiB |
|---|---:|---|---|---:|---|
| SmolLM2 | 16 | 2.218 / 2.200 | 22.074 / 21.603 | 1.022 | 546 / 546 |
| SmolLM2 | 128 | 2.564 / 2.527 | 22.279 / 21.993 | 1.013 | 546 / 546 |
| SmolLM2 | 512 | 6.894 / 6.844 | 24.929 / 23.723 | 1.051 | 546 / 546 |
| Qwen3 | 16 | 4.581 / 4.545 | 55.441 / 55.387 | 1.001 | 1474 / 1474 |
| Qwen3 | 128 | 7.394 / 7.340 | 56.087 / 55.953 | 1.002 | 1474 / 1474 |
| Qwen3 | 512 | 18.664 / 18.593 | 59.648 / 59.564 | 1.001 | 1474 / 1474 |

The smallest order-specific SmolLM2 decode gain was 1.1%. First-token
speed varied by launch order, with a worst ratio of 0.964. Treat Qwen3
differences as noise. All timed 16-token trajectories agreed. The two
frontends also reproduced the archived native answers on each 384-item
panel. The [external suite](../decoder-runtime-suite/) still has accuracy
and speed failures. Neither reference engine was rerun for this screen.

## Reproduction

Use the same decoder-runtime host and the combined_contiguous plans from
the suite's trials.json.gz. Import both capacity-640 exports with
`muxrt import --graph SOURCE DEST --plan PLAN` and use the suite's
16-turn stream with inherited CPU placement. Compile both workers for
sm_120. Only the package worker changes within each comparison.

Run `python3 -Bm replays.benchmarks.graph_baseline HOST CANDIDATE CHECKPOINT AUDIT --capacity 640 --screen-worker CONTROL`
for ONNX. Swap the deployment arguments for PT2. The forward and reverse
JSON files contain the two reports. From AxonMill, run
`python3 -Bm axonmill.compilers.compare_stream_workers --reverse-second FORWARD REVERSE`
to reproduce each summary. Use [quality.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/quality.py)
with the new worker and compare native IDs with the archived suite.

The compressed files contain separate CUPTI profiles from AxonMill
graph_profile with `--trace-copies --decode-steps 15`. The 16 and 512
files use the control and the after file uses the new worker at 512.
Inter-step gaps in each control averaged under 4 microseconds total
per 15-step decode, excluding first-token handoff. At 512 tokens the
mean SmolLM2 attention time per step fell from 286 to 209 microseconds.
Qwen3 stayed near 383 microseconds. Profiles do not supply client timings.

## Oversized sessions

A follow-up on 5a3972b6 tried a [fractional window](fractional/fraction.patch.gz)
for sessions larger than the persistence budget but within the device
window. The CUDA workspace test passed. Repeat the paired comparison above
with the files in fractional/ and AxonMill c42c507. For each length, pool
remaining_ms by worker across both reports and take the median.

| Checkpoint | Next 15 at 16 tokens, ms | At 128 | At 512 |
|---|---|---|---|
| Qwen3 | 55.372 / 55.669 | 55.992 / 56.036 | 59.617 / 59.963 |
| SmolLM2 | 21.585 / 21.565 | 21.969 / 21.965 | 23.714 / 23.719 |

The two paths agreed on timed output IDs. No consistent speedup appeared.
The worker retains the original bypass for oversized sessions. No external
engine or question panel was run for this discarded change.
