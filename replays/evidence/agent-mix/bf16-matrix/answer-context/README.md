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
