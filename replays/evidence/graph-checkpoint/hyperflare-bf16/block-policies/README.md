# Checkpoint-selected prefill policies

We used one [native worker](worker.sha256) built from MuxRT 7f4368d3
with CUDA 13, SM120, cuBLAS and no trial flags. The host came from the
installed a61f45d6 runtime. AxonMill ac98393 selected the projection
order when lowering the graph. We made no changes to the model weights,
activation precision, tokenizer, sampling rules or decoding policy.

All results use one RTX 5060 Ti 16 GiB, Qwen3.5 BF16, BF16 KV, 1024 context
and a single session. No pruning, speculative decoding or prefix reuse.
The same development questions have been used to compare earlier builds.
The [original](../direct-2b-4b/) and [rebuilt](../rebuilt-cores/) peer
runs are archived. Hyperflare was not rerun.

## Results

Lost counts the union of questions answered correctly in either peer
capture but missed by the current plan. The last column counts answers
that were correct under scalar and lost after switching plans.

| Qwen3.5 | Matrix projections in | Correct / 384 | Lost | Lost vs scalar |
|---|---|---:|---:|---:|
| 2B | None | 131 | 3 | 0 |
| 2B | All blocks | 130 | 4 | 4 |
| 2B | Delta blocks | 132 | 3 | 1 |
| 2B | Attention blocks | 133 | 2 | 2 |
| 4B | None | 185 | 4 | 0 |
| 4B | All blocks | 189 | 2 | 0 |
| 4B | Delta blocks | 188 | 3 | 1 |
| 4B | Attention blocks | 188 | 3 | 0 |

The scalar and matrix settings reproduced the earlier [scalar](../tied-allocation/)
and [matrix](../whole-prefill/) worker results, including token IDs and
log probabilities. The delta settings from both graph frontends also
matched. Each comparison covered 828 responses per model and path.
The four 4B policies all missed 11095 and 10802. On 2B the best total
still lost two correct peer answers. No setting passed retention.

The 4B runs and both mixed 2B policies passed every timing comparison
against the rebuilt peer. The scalar and all-matrix 2B runs each missed
the second 512-token first-token comparison. These timings compare
independent captures, not concurrent services.

## Reproduction

1. Run AxonMill's `hybrid-bundle SOURCE PAIR --paired --capacity 1024 --prefill-tail delta-matrix`
   with Torch 2.14.0+cu130, Transformers 5.25.1 and ONNX 1.24.0. See
   [2B](manifest2.json) and [4B](manifest4.json) for checkpoint hashes.
   Both paths produced the same files. The weights and tokenizer also
   matched the [previous unannotated checkpoint manifests](https://github.com/WarpFoundry/AxonMill/tree/b4c1a7a/evidence/paired-checkpoints/geometry).
2. Use the PT2 directory for delta and the ONNX directory for onnx.
   For the three other modes, reuse the PT2 weights and tokenizer with a
   copy of its config. Call `configure_tails(plan, mode)` from
   `axonmill.compilers.hybrid_plan` and serialize the resulting plan.
   A fresh bundle with the same mode also emits those fields.
3. Install the gated-blocks worker and import each directory independently.
   Compare the resolved plan's options.prefill_tails to the ordered
   prefill_tail values in config.json. Run the [sequential client](../direct-2b-4b/prepare-client.sh)
   for each, using the frozen prompts and labels. Each capture includes
   two 30-request timing rounds with 384 questions forward and reverse
   between them. Use fresh runtime caches. Run check-tail-policy.sh on
   the 2B checkpoint to test legacy and invalid configuration handling.
4. Run `bash recheck.sh` here. The replay checks both orders, the common
   inputs, and the uninstrumented scalar and matrix controls. It recomputes
   [retention and timing misses](summary.jsonl) for each run. It compares
   first-token and next-15 medians with the rebuilt peer for 16, 128 and
   512 input tokens, using eight measurements after two warmups per length.
