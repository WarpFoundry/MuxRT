# Greedy ranking and stage selection

On 24 December 2026 we checked two possible explanations for the
[remaining losses](../stage-tails/). All captures used one RTX 5060 Ti
16 GiB, the same original Qwen3.5 BF16 checkpoints and tokenizer, BF16
KV, FP32 recurrent state, one session, 1024 context and greedy top-1.
No pruning, draft, quantization or prefix reuse. Hyperflare 0.7.8
references are the [original](../direct-2b-4b/) and
[rebuilt](../rebuilt-cores/) records. We did not rerun Hyperflare.
These development questions have informed plan selection.

## Before rounding the classifier scores

The starting policies are FFN matrix tails on 2B and mixer matrix tails
on 4B. All 384 questions in both orders matched the recorded tokens and
log probabilities. For each response we read the first 16 ranked tokens
and recomputed their dot products with the original BF16 weight rows and
final BF16 hidden state in FP64. We checked the same 16 candidates only.
The hidden state itself can still contain rounding error.

| Size | Ties at top | Changed winners | Correct before / after | Lost previously correct | Missed peer answers before / after |
|---|---:|---:|---:|---:|---:|
| [2B](2.json) | 25 | 12 | 136 / 132 | 6 | 1 / 3 |
| [4B](4.json) | 29 | 13 | 189 / 191 | 2 | 1 / 1 |

Both original misses were ties. Higher precision recovered both, but
introduced different misses. All 25 changes occurred on ties. These are
offline scores. No alternative classifier ran in a timed service.

## Combining block and stage settings

Each of two block kinds has four schedules. We already measured six of
the 16 combinations in the [block](../block-policies/) and [stage](../stage-tails/)
comparisons. For the remaining ten, use a single forward pass over the union
of questions answered correctly by the scalar control or either peer
(134 for 2B and 189 for 4B). Keep original order. The worker receives
input IDs only, with one fixed setting per run. A miss rules out a
schedule, while a clean result would still need the full panel, both
graph imports and live comparisons. These counts cannot measure overall
accuracy, stability or latency.

Each new schedule missed at least one required answer on each size. All ten
4B schedules missed 11095, as did the six previous settings. No single
2B question was missed by every schedule. All 16 fixed schedules failed
retention for both sizes. This conclusion covers the four stage choices
only. It does not cover arbitrary graph transformations.

## Reproduce

Use a clean MuxRT fac648c4 tree for each probe. Apply the corresponding
patch here with `patch -p1`. Build extensions/hybrid-cuda with CUDA 13,
cuBLAS and MUXRT_HYBRID_ARCH=sm_120. Replace both worker entries in a
disposable a61f45d6 runtime. [Hashes](workers.sha256) are in build order.

1. For rank.patch set NVCC_PREPEND_FLAGS=-DMUXRT_CAPTURE_RANKS at build
   time. Follow the [rank capture protocol](../rank-reference/) with
   AUDIT_STAGE=ffn on 2B and AUDIT_STAGE=mixer on 4B.
2. For grid.patch omit the capture flag and run
   `bash grid.sh HOST MODELS_DIR QUESTIONS HYPERFLARE_BF16_DIR NEW_OUTPUT_DIR`.
   The file names encode size, Delta mode and GQA mode in order.
   In AxonMill cb811c7 use ffn-matrix for ffn and mixer-matrix for mixer.
   The extra environment settings are confined to diagnostic builds.
3. Run `bash recheck.sh` from this directory to validate the captures
   and compare with the recorded [stage results](grid.jsonl).
