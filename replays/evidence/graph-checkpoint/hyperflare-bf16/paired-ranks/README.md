# Does a more precise classifier preserve the required answers?

On 24 December 2026 we checked the frozen Qwen3.5 graph policies on one
RTX 5060 Ti (16 GiB). The [2B](2.report.json) and [4B](4.report.json)
reports cover all 768 prompts per model. MuxRT 6e8c981c's instrumented
worker reproduced every first token and log probability in the
[original Torch Export captures](../fresh-panels-5ea78f6a/).
A second isolated 2B process reproduced all three compressed files byte for byte.
These are untimed diagnostics. The independent Hyperflare records and
[required answer sets](https://github.com/WarpFoundry/AxonMill/tree/dfd487b/evidence/alternating-panels/)
come from the earlier comparison.

| Size | Panel | Native correct / 384 | BF16 ties | FP64 correct / 384 | Changed | Recovered required answers | Newly lost native answers |
|---|---|---:|---:|---:|---:|---:|---:|
| 2B | Development | 136 | 30 | 130 | 10 | 0 | 6 |
| 2B | Holdout | 144 | 26 | 144 | 12 | 3 | 3 |
| 4B | Development | 190 | 27 | 191 | 12 | 2 | 3 |
| 4B | Holdout | 201 | 16 | 204 | 8 | 1 | 1 |

Each request saved the 16 highest BF16 logits and the CPU FP64 dot
products of those same weight rows with the final BF16 hidden vector.
Resolving only ties and reranking the whole shortlist yielded identical
choices across 1,536 requests. Six of nine required answers were tied
for first and recovered. The new choices also lost 13 answers the
current engine got right. We rejected both changes.

Three misses remained below the best score even after reranking.
The gap was 0.06790 on 2B question 243, 0.17371 on 2B question 10816
and 0.04661 on 4B question 11059. Their lengths were 162, 244 and 99.
None can use the aligned scan under the default 16-row divisibility
rule. Of all nine misses only 787 (548 tokens) has a full 512-token
window. The next comparison needs to include the hidden state before
classification on partial windows. This experiment does not establish
which preceding layer caused a change. It cannot recover hidden-state
precision or test rows outside the shortlist.

## Reproduction

Use the [question builder](../../../../benchmarks/decoder_panel/questions/)
and AxonMill dfd487b. From this directory run
`bash test.sh AXONMILL_ROOT PANELS` to check the two reports and reject
duplicate token IDs, missing ranks and changed log probabilities.
The replay also checks the question digests, order and required losses.

For new captures unpack a disposable 5ea78f6a runtime. From the MuxRT
root with CUDA 13 and cuBLAS available, rebuild the diagnostic worker.

```sh
NVCC_PREPEND_FLAGS=-DMUXRT_CAPTURE_RANKS MUXRT_HYBRID_ARCH=sm_120 \
    bash extensions/hybrid-cuda/build.sh "$runtime/plugins"
```

Use the matching Torch Export directories from the original captures
(2B matrix, 4B mixer-matrix, graph rounding). From this directory run
the following commands sequentially. Use absolute paths. Each host
runs one greedy session at context 1,024 with BF16 weights and KV,
FP32 recurrent state, and no pruning, draft or prefix reuse. Each
capture checks the three input files against the archived digests.

```sh
for n in 2 4; do
    bash capture.sh "$runtime/bin/muxrt" "$panels" "$graphs/$n/pt2" "$n" "$records/$n"
done
cp "$records"/{2,4}/*.gz "$records/"
bash replay.sh "$axonmill" "$panels" "$records"
```
