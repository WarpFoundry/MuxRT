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
