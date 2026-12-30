# MXFP8 prefill and decode with one reduction order

**Rejected for release.** On the frozen development panel the new
schedule lost 19 correct answers and gained eight. Across 384 prompts,
the winner changed 43 times. Keep the default MuxRT projection schedule.
The holdout was excluded.

| Development | Correct | Agreed with Flare pass 1 / pass 2 | Missed despite two correct Flare answers |
|---|---:|---:|---:|
| Control | 245 | 336 / 341 | 9 |
| Trial | 234 | 333 / 337 | 14 |

[Ordered picks](answers.json) and [panel comparisons](panel.json)
use the existing [independent Flare passes](../gb206-replay/). The
control uses [A16 answers](../routed-batches/) whose development scores
were reproduced by the [previous worker](../projection-span/).

## Schedule

A single warp owns each reduction from the first to the last group
of 32 columns. The [older experiment](../mx-tile/) split those groups
across four warps and combined partial results. This trial changes
the tiling across tokens and output channels without splitting K.
With at least 24 rows and 32-channel alignment, it processes a rectangle
of 32 tokens and 32 channels using eight accumulator fragments. Other
eligible projections use 8 tokens and 16 channels. Both layouts use the
same SM120a MXFP8 block-scaled matrix instruction and FP32 accumulation.
They read the same E4M3 bytes and E8M0 block scales in checkpoint order.

Shared input projections pack the rounded activations once into existing
scratch. A group falls back as a unit on incompatible shapes or alignment.
Only tile and fanout projections change. The vocabulary head, BF16
mixer, routed W4A16 experts, KV cache, placement plan and recurrent state
retain the control implementation. Matrix instruction rounding still
differs from the control's 128 FP32 column chains.

## GPU trace

Single sample per length on RTX 5060 Ti. Times are sums of kernel
durations in ms. Projection includes MXFP8 activation preparation and
projection kernels, including the unchanged head where applicable.
Decode covers all 15 subsequent tokens.

| Tokens | Prefill projection | All prefill | All decode |
|---:|---:|---:|---:|
| 16 | 11.40 / 15.92 | 41.21 / 37.77 | 195.65 / 335.16 |
| 128 | 66.65 / 16.01 | 208.65 / 115.44 | 198.81 / 338.21 |
| 512 | 263.71 / 59.81 | 829.07 / 459.43 | 208.56 / 348.32 |

Entries show control / trial. Only four of nine requests returned
the same token sequences. The trial also targets SM120a while the
control targets generic SM120. At 512 tokens the grouped expert
projections dropped from 388.56 to 226.12 ms despite unchanged
expert code. Test architecture targeting in isolation before assigning
any end-to-end gain to this schedule.

For orientation, [reference.sh](reference.sh) counts 168 DenseGemmKernel
launches with E4M3 operands per measured Flare prefill across all 15
[archived windows](reference.tsv). At 512 tokens their total was
12.48–12.54 ms per request. The kernel sets differ between engines.
Neither these durations nor the instrumented MuxRT runs qualify as
client speed comparisons.

## Reproduction

From this directory, set CUDA_HOME and make the nlohmann headers
available. Use the same verified checkpoint, AxonMill layout and
development JSON as the [full score replay](../projection-span/).

```bash
bash build.sh "$OUT"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1p')
jq -c '.rows[] | {input_ids:.tokens,max_new_tokens:1,step:512}' "$QUESTIONS" |
    "$OUT/stream" "$MODEL" "$LAYOUT" --execution "$OUT/plugins/mixed-moe/plugin.json" "$gpu" |
    jq -es --slurpfile p "$QUESTIONS" '[to_entries[]|[$p[0].rows[.key].id,.value.token_ids[0]]]' |
    cmp - answers.json
bash check.sh
```

The native test covers every legal span up to 128 rows for twelve
matrix shapes. It compares the output bits to independent one-row
launches, checks untouched tail rows and uses an exact scalar oracle
for K=160. Run the installed trace with the [profiling protocol](../../../../benchmarks/decoder_panel/q4-speed/)
in muxrt mode, round zero, 4096 output bytes, one session and context
2048. Use the regular host import with MUXRT_MODEL_PLUGINS set to
`$OUT/plugins` and MUXRT_LOCAL_STORAGE set to reference. Run
[verify-input.sh](../verify-input.sh) before and after the replay.
