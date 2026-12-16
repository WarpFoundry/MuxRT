# BF16 gold prefixes and active width

The two [SmolLM2 answer panels](../README.md) contain 256 questions.
All runs use the original SmolLM2-1.7B-Instruct checkpoint, four
1024-position slots, full reductions, BF16 weights and 768 MiB of
BF16 KV on one RTX 5060 Ti. The two native workers use row-cache-24.
The extra resident weight views are outside the KV budget. There is
no pruning, prefix reuse or speculation. Timing is excluded here.

## Free generation

Each uninstrumented service receives the same 192 inventory prompts
first singly and then in groups of four. Four greedy tokens must
match the three answer digits followed by the stop ID. This fixed
budget is separate from the earlier 64-token streaming comparison.
The order is fixed, so these observations do not isolate the cause
of changes inside the external service.

| Worker | Correct alone | Correct in fours | Changed sequences |
| --- | ---: | ---: | ---: |
| MuxRT da4ef52d | 19 | 19 | 0 |
| MuxRT ccd4b23e experiment | 19 | 19 | 0 |
| vLLM 0.35.0 | 19 | 19 | 5 |

On inventory/48/19/2 from seed 408024, the baseline and single-request
vLLM produced 30. The experiment and four-request vLLM produced 300.
On inventory/24/6/0 from seed 20261216 the corresponding outputs were
106 and 12. This changes which answers the baseline retains at each
width. The earlier per-question failure remains recorded.

## Gold prefixes

A diagnostic native build records unmasked scores and substitutes
the canonical token after each prediction. vLLM uses trace replay.
Each worker processes one active request at a time. The final stop
is scored too. The score checker uses the smallest ID among tied
highest scores. It requests eight alternatives from vLLM and rejects
an unresolved tie covering all eight. A forced token may otherwise
appear first even when another ID has an equal score.

| Worker | Correct top token out of 2298 | Mean negative log probability | Perplexity |
| --- | ---: | ---: | ---: |
| MuxRT base | 2029 | 0.429897 | 1.537099 |
| MuxRT experiment | 2029 | 0.430700 | 1.538334 |
| vLLM | 2030 | 0.431160 | 1.539042 |

There were 30 tied vLLM positions. After the prefix 30 on the first
example, token 2 (stop) and token 32 (zero) tied on the baseline
and vLLM. After the prefix 1 on the second example, the experiment
favored token 34 over 32 by 0.125 natural log units. Small differences
in average likelihood cannot certify unchanged free answers.

## Replay

Use the shared client environment, SM for the model directory, and
OUT for a new output folder. Set BASE and SPAN to installed CLIs for
the two revisions. Build the score probe in each corresponding source
tree with the updated benchmark scripts and the same device headers
as the worker being evaluated. The scoring build inserts diagnostic
code into a temporary copy of the dense plugin. Do not use this build
for serving or performance measurements.

```bash
T=replays/benchmarks/native_stock
P=extensions/dense-cuda/plain/plugin.json
E=replays/evidence/agent-mix/bf16-matrix/mha-answers/prefix
# Run for each worker with TAG set to base or span and CLI to its unmodified binary.
python "$T/decode_likelihood.py" "$CLI" "$OUT/$TAG" --build
python "$T/decode_likelihood.py" "$SM" "$OUT/$TAG.json" --terminal-profile "$P" --native "$OUT/$TAG/bin/muxrt"
python "$T/answer_width.py" "$SM" "$P" "$OUT/$TAG-width.json" --binary "$CLI"
# Run once for the external control.
python "$T/decode_likelihood.py" "$SM" "$OUT/vllm.json" --terminal-profile "$P" --vllm full
python "$T/answer_width.py" "$SM" "$P" "$OUT/vllm-width.json"
# Inspect the archived files or replace E with OUT.
python "$T/check_answer_width.py" "$E" "$SM" "$P"
```
