# Decode attention when another request finishes

Qwen3-4B on RTX 5060 Ti uses 128-token attention tiles. The former
worker used up to eight partitions for one decode row and four for two
rows. Beyond 512 tokens the latter combines two tiles inside one block.
The order of the softmax and value reductions therefore depended on
another request's lifetime. A small rounding change can affect NVFP4
activation codes and subsequent autoregressive steps.

The CUDA backend now accepts a fixed-eight policy. The dense NVFP4 plugin
selects it to preserve the existing single-session reduction when another
session is active. The backend already allocates eight partial results
per head. The BF16 plugin retains the original width-based policy.

## Controlled peer experiment

Each of 16 inventory prompts has 796 tokens. We submit it with a short
request in a single batch and alternate the long row's position across
cases. Both runs start with the same paired prefill. The short request
emits either one or 64 tokens. The long request emits 64 in both runs.
The checker validates every dispatch, shared start time, width and KV
length. The table counts long outputs that differ at any position,
including continuation past the first stop.

| Precision | Previous | Fixed four | Fixed eight | Selected |
|---|---:|---:|---:|---:|
| BF16 | 4/16 | 2/16 | 2/16 | 4/16 |
| NVFP4 | 16/16 | 0/16 | 0/16 | 0/16 |

Fixed four preserves the previous paired path. Fixed eight preserves the
previous single-row path. Both private variants changed some BF16
sequences across widths, so attention alone does not explain BF16 drift.
This experiment controls the prefill shape. It does not establish that
all possible schedules produce identical outputs.

## Isolated CUDA verification

The [original width-dependent sweep](../../../../decode-pages/README.md)
matched the corresponding vLLM 0.35.0 FA2 graph at each batch width.
To distinguish partition selection from incorrect page writes, we
replayed identical queries and shuffled KV pages at both reference
widths over every length from 1 to 1024. The second query either runs
separately or is a read-only duplicate. FA2 chooses its own split count.

| CUDA partitions | CUDA rows | BF16 elements | Differences vs FA2 width 1 | Differences vs FA2 width 2 |
|---|---:|---:|---:|---:|
| 8 | 2 | 8,388,608 | 0 | 1,097,106 |
| 4 | 1 | 4,194,304 | 550,515 | 0 |

All four sweeps had zero cache differences. Fixed eight explicitly trades
bitwise agreement with the two-row FA2 reference for a consistent
single-row reduction. These are BF16 attention elements before E2M1
packing. The CUDA fixture also checks the FP32 result at boundaries with
two unequal sequence lengths.

## Staggered generation

The [parent protocol](../README.md) fixes the GPU, checkpoint files
per precision, BF16 KV, greedy sampling, 16-token pages and request
schedule. Neither engine prunes, reuses prefixes or speculates. We
reused the archived vLLM 0.35.0 default. MuxRT uses worker timestamps
and vLLM uses asynchronous packets. Input rate includes admission wait.
The median of five warm pairs on the selected worker is shown below.

| Precision | Engine | Incoming tok/s | Ongoing tok/s | Incoming TTFT ms |
|---|---|---:|---:|---:|
| BF16 | vLLM | 4691.85 | 42.17 | 204.61 |
| BF16 | MuxRT | 5302.93 | 48.19 | 181.03 |
| NVFP4 | vLLM | 16718.04 | 106.32 | 57.42 |
| NVFP4 | MuxRT | 18237.43 | 118.15 | 52.64 |

The NVFP4 incoming rate was 2.65% below the previous 18733.17 result.
These timings came from separate processes. We make no incremental
speed claim. Every timing output matched default vLLM.

The short and inventory scores remain 28/32 and 26/32 for BF16, 24/32
and 4/32 for NVFP4, and 24/32 and 14/32 on the independent NVFP4 panel.
No correct item was lost relative to the previous worker. The selected
NVFP4 policy changes some incorrect text. Use `--require-parity` to
enforce the separate gate against every recorded vLLM control. This
still fails on NVFP4. All remaining misses first diverged at index
zero, before decode partitioning could affect those answers.

## Reproduction

Use the [previous environment](../README.md) with the same checkpoints
and CLI. For the two private experiments start from b7796439 in separate
trees. In `muxrt/bf16_split.cuh` replace the final width-dependent return
with `return launch(std::integral_constant<unsigned,8>{});` or the same
line with 4. Build each plugin using its own tree. The previous worker
uses the unmodified tree. Use the new replay scripts with each binary.

```bash
T=replays/benchmarks/native_stock
I=src/plugins/devices/cuda/native/include
python3 "$T/decode_width.py" "$MODEL" "$BIN" width.json
python3 "$T/prefill_slice.py" "$MODEL" "$BIN" timing.json --staggered --mixed --slice-ms 0
python3 "$T/prefill_slice.py" "$MODEL" "$BIN" quality.json --staggered --mixed --slice-ms 0 --quality
python3 "$T/prefill_slice.py" "$FP" "$BIN" holdout.json --staggered --mixed --slice-ms 0 --holdout
nvcc -O3 -std=c++17 -arch=sm_120f --shared -Xcompiler -fPIC -I"$TREE/$I" "$T/split_decode.cu" -o split.so
"$VLLM_PY" "$T/split_decode.py" split.so --batch "$WIDTH" --reference-batch "$REFERENCE"
python3 "$T/check_decode_width.py" bf16 "$BF"
python3 "$T/check_decode_width.py" nvfp4 "$FP"
```

Use native width 2 for eight partitions and width 1 for four. Run both
reference widths. The sweep command exits nonzero on differences and
prints the receipt before exiting. The checker reads gzip receipts in
this directory and its siblings `split4` and `split8`. The latter also
contains the previous worker's peer experiment.

## First-token score gaps

The private probe ran each NVFP4 prompt alone with one output token.
All 128 first tokens matched the selected worker's staggered results.
After the live greedy pick the probe repeats the vocabulary projection
on the same normalized input, retaining its FP32 sum. It checks that
round-to-nearest-even BF16 conversion of every sum gives the live score.
Neither panel had a rounded first-place tie or a winner changed by the
final conversion. The archive retains winners and the first-token scores
of all six vLLM controls. Original inventory questions occur twice.

For items missed against at least one control, the table shows where
that successful control's first token ranked on the MuxRT prompt and
how far its unrounded score fell below the MuxRT maximum.

| Panel | Item | Rank | Logit gap |
|---|---|---:|---:|
| Original | add/6 | 2 | 2.31 |
| Original | 5 | 3 | 11.89 |
| Original | 25 | 5 | 7.21 |
| Original | 35 | 3 | 8.41 |
| Independent | lookup/2 | 5 | 14.81 |
| Independent | lookup/27 | 8 | 19.92 |

This isolates the last BF16 conversion on standalone prompts. It does
not verify the preceding normalization, dot product or hidden states.
The probe is excluded from timing and production builds.

```bash
python3 "$T/readout_margin.py" "$BIN" "$TMP/probe"
python3 "$T/readout_margin.py" "$TMP/probe/bin/muxrt" margins.json --model "$FP"
python3 "$T/check_readout_margin.py" "$FP"
```
