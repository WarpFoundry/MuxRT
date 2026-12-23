# Intermediate BF16 rounding in graph checkpoints

On 24 December 2026 we compared native rounding with the boundaries
recorded by AxonMill's gated decoder operators. We kept the
[stage settings](../stage-tails/) fixed. The GPU was an RTX 5060 Ti
16 GiB. Both sizes used the original weights, BF16 KV, FP32 recurrent
state, 1024 context and one greedy session without pruning, draft or
prefix reuse. The [original](../direct-2b-4b/) and [rebuilt](../rebuilt-cores/)
Hyperflare 0.7.8 results are archived. The peer was not rerun.

## Results

| Qwen3.5 | Matrix tails | Native / 384 | Graph / 384 | Changed choices | Previously correct lost | Missed across peer builds |
|---|---|---:|---:|---:|---:|---:|
| 2B | FFN | 136 | 130 | 14 | 7 | 4 |
| 4B | Mixer | 189 | 190 | 6 | 0 | 1 |

Both orders of the 384 questions returned the same answers and scores.
These development runs do not measure generalization. The 4B result
still misses 11095. The 2B result rules out a global switch.

The [native](native-rotary.json) and [graph](graph-rotary.json) unit-pair
checks differed from the exported factors at 32,702 and zero positions
respectively out of 9,437,184 BF16 elements. That test isolates frequency
generation. It does not prove equivalence of the complete computation.

## Reproduction

Build with CUDA 13, cuBLAS and MUXRT_HYBRID_ARCH=sm_120. Use the a61f45d6
host archive with both worker entries replaced in an isolated installation.
See [hashes](tools.sha256).

* For the direct probe apply `patch -p1 < probe.patch` to 562e0e37. Set
  AUDIT_ROUND=1 and AUDIT_STAGE=ffn for 2B or mixer for 4B. Run quality.sh
  with --scores, adding --context-tokens 1024 --max-sessions 1 to the import.
  These environment flags exist only in the probe.
* For the checkpoint runs build 3810b42d without the patch. Use AxonMill
  83deab3 hybrid-bundle with --paired --capacity 1024 --graph-rounding
  --prefill-tail mixer-matrix for 4B. Check the [manifest](manifest4.json)
  and verify the imported worker options. Run the [pinned client](../direct-2b-4b/prepare-client.sh)
  separately for each deployment. Each timing round uses two warmups
  and eight measured requests per length. The reference for timing is
  the rebuilt peer. No timed graph run was made for 2B.
* Build check-rotary.cu with -arch=sm_120 -std=c++17 -O3, then run with
  and without --graph-rounding. Compare the outputs with AxonMill
  rotary_replay. The probe covers 8,192 positions for each of ten cases.

Run `bash recheck.sh` to reproduce [quality](quality.jsonl) and
[timings](timing.jsonl), including the cross-import comparison.
