# RMSNorm reductions and NVFP4 first tokens

The [previous score probe](../full-cache/readout/stable/README.md#first-token-score-gaps)
traced all missed answers to first-token differences and ruled out the
final BF16 score conversion on its standalone replays. We tested the
two RMSNorm sites that feed quantized projections in Qwen3-4B prefill.

Each private build starts from the same dense CUDA source at 3c0840c6.
The first number counts warps for post-attention normalization before
gate/up. The second counts warps for the following block's input after
the MLP. Eight warps use four channels per lane across 1024-channel
stripes. Sixteen use eight consecutive channels per lane. The baseline
8/16 worker uses the deployed binary. Each alternative transfers the
existing reduction, including its multiply-add order, to the other site
while preserving that site's residual rounding. The embedding and pure
decode kernels stay unchanged. We excluded paused requests. All runs use
the same GPU, model files, greedy picking, BF16 KV, no pruning, no prefix
reuse and no speculative decoding. No timing claim uses these experiments.

## Scores

Each panel contains 32 short prompts and 32 inventory prompts. The
original inventory column repeats its 16 prompts. The independent panel
contains 64 distinct inputs. Each response runs for 64 tokens, with
answers scored through the first stop. A miss is a prompt instance solved
by at least one of the six archived vLLM 0.35.0 controls and missed by
the candidate. The checker prints IDs including repeated inventory rows.

| Post / following | Original short | Original inventory | Misses | Independent short | Independent inventory | Misses |
|---|---:|---:|---:|---:|---:|---:|
| 8 / 16 | 24 | 4 | 7 | 24 | 14 | 2 |
| 16 / 8 | 24 | 8 | 3 | 24 | 11 | 6 |
| 16 / 16 | 23 | 6 | 6 | 24 | 8 | 8 |
| 8 / 8 | 25 | 10 | 2 | 24 | 12 | 5 |

All three alternatives lose previously correct independent items.
In particular, 8/8 gains six original inventory answers in aggregate
but misses independent items 7, 20 and 23 that production answered.
None passes the all-control accuracy gate.

## Reproduction

Use the [parent replay environment](../README.md). The private builder
copies the plugin into a new folder and uses the existing CLI. Use a
separate output directory for each worker. Run one GPU process at a time.

```bash
T=replays/benchmarks/native_stock
python3 "$T/rms_trees.py" "$BIN" "$TMP/16-8" 16 8
for task in quality holdout; do
    python3 "$T/prefill_slice.py" "$FP" "$TMP/16-8/bin/muxrt" "$task.json" \
        --staggered --mixed --slice-ms 0 "--$task"
done
python3 "$T/check_rms_trees.py" "$FP"
```

Repeat for 16/16 and 8/8. The checker uses gzip receipts under each
variant directory, with the independent replay in its holdout subfolder.
The production receipts are reused from the previous replay. The checker
also verifies the compilation profiles and all six control receipts
for each panel.

## Arithmetic inside each lane

We inspected the fresh 128 compilation directory recorded in the
[vLLM reduction replay](../nvfp4-reductions/README.md). The archived
`arithmetic.json` identifies PTX by SHA-256 and records the packed
FP32 multiply and fused multiply-add instructions before the first
warp shuffle. Metadata hashes link the four kernels to the fresh
control profiles. Warp counts alone do not specify contraction order.

For the post-attention 16-warp alternative we fuse the first square
into the second square at distance two, retaining the additions at
distances four and one. For the following eight-warp alternative we
round the first stripe's square and fuse the second stripe's square
into it. The other two combinations of site and width retain production
arithmetic. The `fma-*` directories use these changes in prefill only.

In the original panel, changing both sites on 16/8 reduced first-token
differences against fresh 128 from 4/64 to 0/64. Its scores became
24 and 10. All item grades matched fresh 128, although eight incorrect
answers had different text. The alternative still missed sort/2 against
other controls. For 16/16 the original panel had 14 first-token
differences and four grade differences versus both 320 controls despite
identical aggregate scores. Matching reduction widths and these local
arithmetic instructions does not establish kernel equivalence.

On the independent panel the 16/8 first-token gap also fell from 4/64
to 0/64. All grades again matched fresh 128, with five differences in
incorrect answer text. This gives 128/128 matching first tokens and
grades across both panels against this configuration. The independent
scores of 24 and 10 still fall short of the deployed inventory score
of 14. The 16/16 alternative retained four independent first-token
differences and four grade differences against the 320 controls.
No selection between these kernels uses the evaluation answers in
the inference path.

## Chunk limits and arithmetic reproduction

We repeated both the production 8/16 and the initial 16/8 worker with
`--chunk 128` in addition to the default mixed cap of 320. All 256
first-token comparisons matched across the two panels and two workers.
The checker verifies actual chunk lengths and that incoming prefill
shared a dispatch with the ongoing decode. It makes no claim about
other chunk schedules.

Append `--contract` to each private build command for the multiply-add
experiments. Run the same quality and holdout commands on each new
binary. To reproduce the instruction inventory, point the command below
at the fresh 128 AOT cache's `inductor_cache/triton/0` directory. The
profile script reads metadata and PTX without executing cached code.

```bash
python3 "$T/rms_tree_profile.py" "$TRITON_DIR" > arithmetic.json
python3 "$T/check_rms_trees.py" "$FP" --require-parity fma-16-8
```

The strict command exits nonzero if any control solved a prompt instance
missed by the specified worker. The ordinary audit reports the misses
for every candidate.
