# First mixer after normalization on RTX 5060 Ti

Changing the Flare prefill graph changes the output for identical
normalized rows. In the independent replay, 127 of 3,072 positions
changed after the first mixer between the 128 and 256 graphs. The
256 and 512 graphs gave byte-identical outputs at all four boundaries.
This provides one mechanism for variation when graph selection changes.
It does not explain the [variation within a single graph](../reference-lengths/).

## Same inputs, different graph shapes

Use both [first normalization](../first-mix/) sets. Concatenate consecutive
128-row blocks for the larger graphs, then restore the original row order.
The mixer has no interaction between positions. These are isolated launches
on complete groups of 128, 256 or 512 rows. They do not measure sequence
accuracy or the behavior of padded rows.

The table compares 128 with 256. Each cell counts affected positions
and then unequal BF16 words. See [shape comparisons](shapes.txt) in
stage order, with a zero-based stage number in column two.

| Stage | Archived prompts (1,024 rows) | Synthetic input (2,048 rows) |
|---|---:|---:|
| Down projection | 97 / 104 | 204 / 215 |
| Injection logits | 3 / 3 | 2 / 2 |
| Scaled SiLU | 95 / 100 | 193 / 203 |
| Merged activation | 43 / 280 | 84 / 506 |

## Independent implementations

The standalone reference continues the [verified GB206](../gb206-replay/)
prefix. It reads four consecutive nodes for matrix multiplication,
split-K reduction, scaled SiLU and the fused up projection with gating.
The first kernel ordinal is 36 for 128 and 256 rows and 34 for 512.
The executable uses new buffers, local alpha and beta scalars, the
CUDA tensor map address replacement API, captured grid dimensions and
dynamic shared memory. It reconstructs the packed projection from the
256 down rows and four injection rows of the layer payload with zero
padding to 272 rows. Output hashes include the padding, numerical
comparisons exclude it.

The native executable reads the original checkpoint directly. It
compares the production projection dispatcher and a trial using BF16
matrix instructions with FP32 accumulators. Both paths are given a
byte-matched normalization boundary. The trial splits the wide input
into interleaved 64-column tiles. For 128 rows it assigns tiles to four
partitions, each using three accumulation chains and a merge order
that rotates across eight-row bands. For 256 and 512 rows it uses three
partitions and one chain per partition. The up projection uses a single
chain. The trial computes down and injection separately and materializes
the up projection before the existing gate and merge.

The comparison reads the down projection and injection logits at the
BF16 boundary used by their consumers. To isolate an individual stage,
the diagnostic process also supplies reference down values to the
native SiLU and reference SiLU values to the native up projection.
No engine request uses intermediate reference values. The reference
modules are loaded only by the separate local fixture.

## Isolated agreement and engine decision

The native trial matched all six recorded comparisons at every tested
shape. Each graph size used the same 3,072 positions. A second run
independently generated normalization inputs in each process and
reproduced the six reference digests. Here are the control mismatch
counts across both sets using that common normalized input.

| Graph rows | Down | Injection | SiLU | Merged | SiLU on same input | Merged on same input |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 182 | 2 | 175 | 422 | 0 | 24 |
| 256 | 445 | 7 | 424 | 1,200 | 0 | 26 |
| 512 | 445 | 7 | 424 | 1,200 | 0 | 26 |

**Rejected for default service.** The [development panel](panel.json)
used the original checkpoint, the [input cache plan](../input-cache/)
and a separate native stream built from c76df23d. The engine trial
applied paired normalization and partitioned products to the attention
and MLP mixers during multi-row prefill. It chose four partitions up to
128 input rows per grant and three above that threshold. It preserved
the single-row path and final vocabulary mixer.

This extrapolation to all layers and partial grants changed 54 answers,
losing 20 and gaining 15. Correct answers fell from 245 to 240 out of
384. Misses on common successes of both [Flare passes](../gb206-replay/)
rose from 9 to 15. These results cannot establish which graph Flare
selected per question, equivalence at later layers or stability when
changing grant sizes. The holdout was excluded. There is no service
speed claim for this trial.

## Reproduction

Run `bash check.sh` here for archived summaries and development scoring.
For a fresh replay use the same locally verified core, CUDA 13, SM120a
and nlohmann/json include environment as the [first mixer input](../first-mix/).
Use the original nine shards, native layout and development questions.

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash replay.sh "$CORE" "$MODEL" "$LAYOUT" "$QUESTIONS"
```

The [stage results](results.txt) list set, graph rows, implementation,
stage, values checked, unequal BF16 words, maximum absolute error and
relative L2 error. The shape digest check is independent of numerical
thresholds. The fixture checks file identities before loading modules.
It does not reproduce the server scheduler or all graph attributes.
