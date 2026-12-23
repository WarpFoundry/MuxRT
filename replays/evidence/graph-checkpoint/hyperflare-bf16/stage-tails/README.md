# Separating the two prefill stages

On 24 December 2026 we compared matrix reductions on the final incomplete
rows of the feed-forward network alone (FFN) and the attention or recurrent
mixer alone. The other stage retained its usual scalar remainder. The
policy stays fixed across all prompts, including the reverse pass and
timing runs. The classifier and single-token decode did not change.

## Development panel

| Qwen3.5 | Policy | Correct / 384 | Missed across both peer runs | Lost vs scalar | Gained vs scalar |
|---|---|---:|---:|---:|---:|
| 2B | scalar | 131 | 3 | 0 | 0 |
| 2B | FFN | 136 | 1 | 0 | 5 |
| 2B | mixer | 132 | 1 | 1 | 2 |
| 4B | scalar | 185 | 4 | 0 | 0 |
| 4B | FFN | 189 | 2 | 1 | 5 |
| 4B | mixer | 189 | 1 | 0 | 4 |

We used one RTX 5060 Ti 16 GiB, BF16 weights and KV, FP32 recurrent state,
1024 context, one session, greedy top-1, no pruning, no draft, no prefix
reuse. We used the [scalar control](../block-policies/), [original](../direct-2b-4b/)
and [rebuilt](../rebuilt-cores/) Hyperflare 0.7.8 captures. Hyperflare
was not rerun. The rebuilt peer scored 130 and 188. The original peer
answered question 11012 correctly on 2B. Both peers answered 11095
correctly on 4B. The new policies still miss those answers. Neither
policy meets the retention requirement. This panel informed policy
selection and cannot measure generalization.

## Reproduction

The diagnostic build applies `patch -p1 < probe.patch` at MuxRT 1f78b554.
Build extensions/hybrid-cuda with CUDA 13, cuBLAS and MUXRT_HYBRID_ARCH=sm_120.
Replace both hybrid and gated-blocks workers in a disposable a61f45d6
runtime. Run [run-sequential.sh](../../../../benchmarks/decoder_panel/run-sequential.sh)
with only TEST_FFN=1 or only TEST_MIX=1. Those switches exist only in
the diagnostic build. Some probe timings overlapped CPU export work.
Use them for screening only.

For the checkpoint runs, build MuxRT 965542f7 with the same toolchain and
no diagnostic patch. AxonMill 20e124f hybrid-bundle used --paired --capacity
1024 with --prefill-tail ffn-matrix for 2B and mixer-matrix for 4B. Import
each graph separately with --context-tokens 1024 --max-sessions 1.
Run the same [pinned client](../direct-2b-4b/prepare-client.sh) on each
deployment. The [binary hashes](tools.sha256) distinguish the diagnostic
worker, checkpoint worker, host and client.

Run `bash recheck.sh` to verify both export manifests, the 828 response
comparisons per path and the [results](summary.jsonl). Each latency
comparison uses the median of eight measurements after two warmups at
16, 128 or 512 input tokens. Each of two rounds checks first token and
the next 15 tokens separately against the rebuilt peer.
