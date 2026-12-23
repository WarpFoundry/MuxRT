# Separate Qwen3.5 answer panel

We froze [384 labels](labels.json) in 948a327b before collecting the
results on 24 December 2026. The [Rust builder](../../../../benchmarks/decoder_panel/questions/)
reconstructs both sets from the original MMLU-Pro test split. The new
panel excludes 2,944 question IDs from seven earlier label files. It
contains 12 prompts longer than 512 tokens, with a maximum of 709.
Only the first generated letter counts. These measurements cover the
selected six subjects and cannot establish accuracy across other tasks.

| Size | Source | Hyperflare | Direct | Graph pair | Lost vs source (graph) |
|---|---:|---:|---:|---:|---:|
| 0.8B | 111 | 107 | — | 112 | 0 |
| 2B | 148 | — | 144 | 144 | 5 |
| 4B | 201 | — | 200 | 201 | 1 |

The [per-question changes](comparisons.jsonl) compare direct loading with the frozen export policies. On 2B the two paths scored equally but exchanged two correct answers each. On 4B both paths missed 531 and the graph pair gained 7422. The difference between paths includes the policy change. Dashes mark unavailable measurements.

## Controls

One RTX 5060 Ti 16 GiB ran the unmodified MuxRT 5ea78f6a installation,
AxonMill 50111a6 exports and the same Qwen3.5 text checkpoints as in the
[development comparison](../installed-graphs-5ea78f6a/). The services used
one greedy session, BF16 weights and KV, FP32 recurrent state, 1,024
context and no pruning, speculation or prefix reuse. The source column
uses AxonMill source_panel on the original BF16 checkpoint with eager
attention and no cache. The source is an accuracy control only.

On 0.8B we ran both imports against fresh Hyperflare 0.7.8 processes with
persistent scheduler costs disabled. MuxRT used the base memory budget.
All 24 latency checks passed. The sampled peaks were 1,520 MiB for MuxRT
and 1,658 MiB for Hyperflare. Both engines repeated every choice.
Hyperflare changed log probabilities on questions 5020 and 5052
(566 and 610 tokens). The [strict verdict](0.8/report.json) failed.
The host, worker, checkpoints and model descriptions matched the previous
installation. The locally built Go client's binary hash differed.

On 2B and 4B the graph settings were fixed before the new test. No
Hyperflare captures for this panel were available at these sizes.
We kept the earlier reference answers separate. The two panels have
different questions and cannot be compared row by row.

## Replay

Run `bash recheck.sh /path/to/holdout.json | diff - comparisons.jsonl`
here with pipefail enabled. Rechecking a recorded failure is distinct
from passing release qualification.

For new captures use [run-paired.sh](../../../../benchmarks/decoder_panel/run-paired.sh)
with --base-only and --fresh-peer on 0.8B. On 2B and 4B follow the
[installed export procedure](../installed-graphs-5ea78f6a/), adding
--holdout before the graph runner arguments. Run
`bash direct.sh HOST MODELS_ROOT HOLDOUT_JSON NEW_DIR` on the same
machine to check the direct imports with the pinned Go client.

For each original checkpoint, run AxonMill 50111a6 source_panel with
holdout.json and the matching manifest (0.8/checkpoint.sha256 or
../direct-2b-4b/checkpointN.sha256). A second pass with AxonMill dcc2710
added `--disjoint-from questions.json` and produced the [recorded hashes](repeat.sha256).
After removing the added disjoint_from_sha256 field, both passes matched
on all three checkpoints, including scores, margins and ranks.
