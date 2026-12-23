# Qwen3-4B BF16 post-attention reduction on 896 additional questions

The [sampler](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/next_subjects.py) excludes
2,048 distinct question IDs from six earlier label files. The two
[512-question formats](../unseen-subjects/README.md) share IDs.
From the same local MMLU-Pro test split the sampler takes 64 remaining
examples per subject, interleaves all 14 subjects and appends the answer
lead-in. The 896 inputs total 189,100 tokens. The label file records the
input schedule digest, acceptable choices and correct answer letters.
Only a single unconstrained greedy token equal to the expected letter ID
scores a point. Six outputs per engine were invalid. This is an answer
format test and does not measure accuracy with reasoning enabled.

On one RTX 5060 Ti the order was vLLM 0.35.0 AsyncLLM, MuxRT striped,
then MuxRT grouped. Each service had four 1024-token slots, full reductions,
the same unpruned BF16 weights and BF16 KV, no prefix caching or speculation.
Both MuxRT runs used the same adaptive worker from f471c650, the default
opening rule and projection-cache-36. The grouped descriptor omitted
the policy, as was customary before explicit recording. The striped
descriptor changed only bf16_post_norm. One warmup group was excluded.

| Policy | Correct | Changed IDs vs vLLM | Lost vLLM successes | Gained | Input tok/s |
|---|---:|---:|---:|---:|---:|
| vLLM | 405 | 0 | 0 | 0 | 5538.05 |
| Striped | 405 | 0 | 0 | 0 | 5690.01 |
| Grouped | 408 | 12 | 1 | 4 | 5688.93 |

Grouped lost question 6250 and gained 3655, 5711, 8422 and 11816.
The default still fails strict answer retention. Striped matched vLLM
but gave up four correct grouped answers. Neither result establishes
a universal accuracy ranking. Each rate uses client time through the
last first output per burst, with one service order and different
resident memory use. These are diagnostics only.

In a separate [mixed replay](../varied/budget/README.md) with a 10,000 MiB
ceiling, striped selected gate-cache-15, scored 60/64 and matched the
archived first vLLM run before EOS on every prompt. Forced generation
after EOS changed 16 of 64 rows. The receipt is mixed.json.gz.

## Reproduction

Set DATA to the same MMLU-Pro Parquet file and BF to Qwen3-4B. Use
the shared client environment with pyarrow. Use two copies of the
same installation, setting only bf16_post_norm to striped in the
second qk-norm plugin descriptor. To capture new runs use an empty OUT
directory and run each command after the preceding GPU service exits.

```sh
T=replays/benchmarks/native_stock/next_subjects.py
E=replays/evidence/agent-mix/bf16-matrix/next-subjects
python "$T" "$DATA" "$BF" "$OUT" --capture vllm
python "$T" "$DATA" "$BF" "$OUT" --capture striped --binary "$STRIPED"
python "$T" "$DATA" "$BF" "$OUT" --capture grouped --binary "$CLI"
python "$T" "$DATA" "$BF" "$E" --require-retention striped
python "$T" "$DATA" "$BF" "$E" --require-retention grouped
```

The last check returns 1 on the archived grouped loss. Set E to OUT
to check fresh measurements. To exercise the reference check with
an existing deployment imported with four sessions, export batch 44
from the archive. This diagnostic batch contains the known difference.

```sh
python "$T" "$DATA" "$BF" "$E" --reference-batch 44 > reference.json
"$CLI" tune "$DEPLOYMENT" reference.json
```

With the updated worker and a 10,000 MiB limit, grouped rejected request
2 and striped passed both base and 15-layer layouts. Replacing the first
expected token with -1 aborted a subsequent tune and left the previous
cache file byte-identical. Changing the norm requires reimporting with
the corresponding plugin descriptor. No answer labels enter the worker.
