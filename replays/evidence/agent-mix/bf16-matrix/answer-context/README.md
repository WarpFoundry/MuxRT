# Qwen3-4B BF16 answer retention on RTX 5060 Ti

Seed 51798421 gives 32 short questions and 32 warehouse lookups. Both
engines used the same original model, tokenizer and inputs, BF16
activations and KV, full reductions, 16-token pages, greedy generation,
four 1024-token slots, no pruning, no speculation and no prefix reuse.
MuxRT used projection-cache-36. Resident weight layouts can differ.
A single shared client measured each engine in isolation. Each fresh
process warmed up with one four-request burst before the 16 measured
bursts of 64 outputs per request. The first window ends at the last
first token. Subsequent throughput counts only tokens delivered later.

| Order | Engine | Input tokens/s | Subsequent tokens/s | Short | Lookup |
|---|---|---:|---:|---:|---:|
| First pair | vLLM 0.35.0 | 5745.23 | 187.00 | 28/32 | 27/32 |
| First pair | MuxRT | 6078.08 | 231.49 | 29/32 | 26/32 |
| Second pair | MuxRT | 6077.92 | 231.06 | 29/32 | 26/32 |
| Second pair | vLLM 0.35.0 | 5775.77 | 187.12 | 28/32 | 27/32 |

The strict gate failed in both orders. Both engines scored 55/64.
MuxRT dropped the leading zero in lookup/20,
returning `56` where the reference requires `056`. Its additional
success on add/0 (`76361` versus `76351`) cannot offset this loss.
The scorer uses the complete text up to the stop marker and permits
spaces after commas for the short tasks. No numeric conversion is used.

## Batch context

The diagnostic selected every question whose decoded answer differed
among the four receipts. It replayed each prompt alone, in the original
four-request burst and with the same four requests in reverse order.
These extra runs retain the full output budget and do not enter the timed
comparison.

| Question | Engine | Solo | Original | Reversed |
|---|---|---|---|---|
| add/0 | MuxRT | 76361 | 76361 | 76361 |
| add/0 | vLLM | 76361 | 76351 | 76351 |
| lookup/20 | MuxRT | 56 | 56 | 56 |
| lookup/20 | vLLM | 056 | 056 | 056 |

The lookup divergence persists in isolation. This permits a single-prompt
numerical investigation. The observed addition result on vLLM depends on
the batch. A reversal alone did not change any of these answers.

## Reproduction

Use the [shared client environment](../../four/refresh/shared-client/README.md).
The final command intentionally exits with status 1 on the archived
receipts because a baseline success was lost.

```sh
T=replays/benchmarks/native_stock
R=replays/evidence/agent-mix/bf16-matrix/answer-context
D=$(mktemp -d)
for tag in bf16-vllm bf16-muxrt bf16-reverse-muxrt bf16-reverse-vllm; do
    set --
    case "$tag" in *muxrt) set -- --binary "$CLI" ;; esac
    python "$T/client_burst.py" "$BF" "$D/$tag.json" --stream --seed 51798421 "$@"
done
python "$T/answer_context.py" "$D" "$BF" --seed 51798421 --binary "$CLI"
python "$T/answer_context.py" "$R" "$BF" --seed 51798421
python "$T/check_client_burst.py" "$R" "$BF" bf16 --stream --seed 51798421
```

## Scores on common prefixes

A separate diagnostic ran one active prompt at a time in a four-slot
deployment. It recorded the greedy decision, then supplied the canonical
token to both engines for the next step. This excludes stop tokens.
The instrumented native worker and vLLM trace mode are untimed.

| Engine | Correct next tokens | Mean negative log likelihood | Perplexity |
|---|---:|---:|---:|
| MuxRT | 813/827 | 0.162106 | 1.175985 |
| vLLM | 815/827 | 0.162358 | 1.176281 |

Two winners differed. At zero-based position 157 (sort/1, fourth
token), vLLM tied IDs 18 and 220 while MuxRT preferred 220 over 18
by 0.75. The scorer accepts a space after a comma. At position 791
(lookup/20, first token), vLLM tied IDs 15 and 20 and selected 15
(`0`). MuxRT preferred 20 (`5`) over 15 by 0.75. The measured gap is
the difference in log probabilities of the preferred token and the
reference token. A tie-breaking change alone cannot fix that native
decision. The comparison does not locate the first numerical difference
inside the network. The existing exact-answer failure still stands.

```sh
python "$T/decode_likelihood.py" "$CLI" "$D/probe" --build
python "$T/decode_likelihood.py" "$BF" "$D/score-muxrt.json" --answer-seed 51798421 --native "$D/probe/bin/muxrt"
python "$T/decode_likelihood.py" "$BF" "$D/score-vllm.json" --answer-seed 51798421 --vllm full
python "$T/check_answer_context_scores.py" "$D" "$BF" --seed 51798421
python "$T/check_answer_context_scores.py" "$R" "$BF" --seed 51798421
```
