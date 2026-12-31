# Joint Tensor Core prefill trial

This isolated SM120a stream tests whether three changes together recover
accuracy lost under separate dispatch trials. It uses cf757571 and the
same [host input cache plan](../input-cache/inputs.json) with 512-row
chunks, E4M3 KV, W4A16 routed experts and FP32 output logits. Each
development prompt generates one greedy token. The holdout is excluded.

* Use the [full reduction MXFP8 tiles](../mx-span/) for eligible dense
  projections before the terminal expert. Each warp covers the full
  input dimension. The packed activation scales share existing scratch.
* Use the existing BF16 matrix path for gate, up and down in aligned
  224-job capacity waves. Skip the optional gate recomputation. Smaller
  waves use the production dispatch. The checkpoint keeps its E2M1
  codes, E4M3 scales and global multipliers.
* At the final shared expert and vocabulary head, use BF16 activations
  directly, following the [observed phase split](../mx-phases/).
  This does not establish exact Flare accumulation or output precision.

The historical single-change rows use the [dense](../mx-span/),
[routed](../routed-mma/) and [terminal BF16 input](../vocabulary-rounding/)
trials on the same ordered questions. The [reference passes](../gb206-replay/)
are fixed. No answer selection across trials or passes is performed.

## Development results

**Rejected.** The joint trial lost 22 correct answers and gained 13.
Both Flare passes answered 230 prompts correctly in common. The last
column counts misses among those 230. Agreement counts use all 384 IDs.

| Dispatch | Correct | Agreed with Flare 1 / 2 | Changed | Lost / gained | Misses |
|---|---:|---:|---:|---:|---:|
| Control | 245 | 336 / 341 | 0 | 0 / 0 | 9 |
| Dense | 234 | 333 / 337 | 43 | 19 / 8 | 14 |
| Routed | 232 | 332 / 325 | 37 | 20 / 7 | 17 |
| Terminal | 245 | 337 / 339 | 6 | 2 / 2 | 9 |
| Joint | 236 | 332 / 328 | 48 | 22 / 13 | 15 |

The joint trial changed 16 answers where all three single changes had
retained the control pick. Three misses on common reference successes
persisted across all five MuxRT runs. The [ordered comparisons](report.json)
show why the joint result cannot be predicted by adding individual
gains or losses. These outcomes cannot identify the first differing
intermediate tensor. The default worker remains unchanged.

## Replay

Run `bash check.sh` to check the archived stream, ordered token picks,
pool limits and report. On the same RTX 5060 Ti, use the native CUDA
toolchain with nlohmann/json on the include path and run
`systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 bash replay.sh MODEL LAYOUT QUESTIONS.json`.
Use the original Qwen4 FP4 checkpoint, its matching layout and the
frozen development input. The script checks the input digest, descriptor,
shards and all 384 predictions. The recorded pool is the sealed allocation
at startup. The trial had no service timing or decode comparison.

A second build in a different temporary directory reproduced the patched
sources, plan and input digest. Executable hashes differed. Both builds
produced the same 52,812 lines of function names and instructions from
`cuobjdump -sass` with this filter.

```sh
cuobjdump -sass "$STREAM" | awk '/Function :/{print $3} /\/\*[0-9a-f]+\*\//{print}' | sha256sum
# bf0e6acccb55b6b573d7484aa3a25e2448217240476f31c1ea53f8e1a886d1c5
```
