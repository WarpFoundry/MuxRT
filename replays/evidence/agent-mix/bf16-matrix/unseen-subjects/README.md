# Eight additional MMLU-Pro subjects on Qwen3-4B BF16

The [original six-subject sampler](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/channel_panel.py)
selects business, economics, history, math, philosophy and psychology.
This replay covers biology, chemistry, computer science, engineering,
health, law, other and physics, with 64 distinct questions each.
The source is the [TIGER-Lab MMLU-Pro test split](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro).
The script checks the exact local Parquet digest. The labels record question
IDs, acceptable choices, targets, tokenizer and schedule hashes. No question
text or weights are committed.

The plain panel was frozen in a9a929a5 before measuring it. The original
answer lead-in was added as a second control in bff96182 after noticing
many non-letter responses on the plain panel. Both use the same 512
questions. The lead-in adds five input tokens per question. Each request
allows one unrestricted greedy token. Only the exact expected letter ID
scores a point. A non-letter or an out-of-range choice counts as wrong.
This evaluates first-token answers without reasoning or answer extraction.
Results apply only to this subset and scoring protocol.

## Results

Both services ran alone on the same RTX 5060 Ti with original unpruned
weights, BF16 activations and KV, full reductions, greedy sampling, four
1024-token slots, no prefix reuse and no speculation. MuxRT used
projection-cache-36. The extra resident weight views differ. The first
pair ran vLLM 0.35.0 then MuxRT, each at widths one then four. The
second pair reversed both orders and started fresh services.
One warmup burst per width is excluded. Each engine returned the same
first tokens across its four runs per prompt format.

| Format | MuxRT correct | vLLM correct | Invalid MuxRT / vLLM | Different IDs | Lost / gained vs vLLM |
|---|---:|---:|---:|---:|---:|
| Plain | 158 | 157 | 162 / 162 | 8 | 1 / 2 |
| Lead-in | 209 | 211 | 1 / 0 | 7 | 4 / 2 |

Both panels fail the strict answer retention check. With the lead-in,
MuxRT also lost two points in aggregate. The small paired differences
do not establish a general accuracy difference for either engine.

Each throughput uses total input tokens divided by summed client time
to the last first token per burst. This includes first-token selection
and delivery. There are no subsequent tokens to measure decode.

| Format and width | Input tokens | MuxRT tok/s, pairs 1 / 2 | vLLM tok/s, pairs 1 / 2 | Gains |
|---|---:|---:|---:|---:|
| Plain × 1 | 116437 | 4999.5 / 4977.7 | 4649.9 / 4655.4 | 7.52% / 6.92% |
| Plain × 4 | 116437 | 5722.9 / 5725.9 | 5655.0 / 5682.5 | 1.20% / 0.76% |
| Lead-in × 1 | 118997 | 5010.3 / 4994.9 | 4568.0 / 4652.7 | 9.68% / 7.35% |
| Lead-in × 4 | 118997 | 5717.9 / 5734.9 | 5668.0 / 5707.4 | 0.88% / 0.48% |

The four-request subset with longest input from 129 to 256 had negative
margins in both orders. There were 20 bursts on plain and 16 on lead-in.
The other measured length bands were positive in both orders. The narrow
four-way margins are sensitive to system load and request grouping.

## Reproduction

Use the [shared-client environment](../../four/refresh/shared-client/README.md)
with pyarrow and the local MMLU-Pro test Parquet file. Set BF to the
Qwen3-4B checkpoint and CLI to the installed executable. Each audit
returns status 1 if an answer from either baseline order was lost or
if a throughput comparison fails. The archived production comparisons
are expected to return 1 on accuracy.

```sh
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix/unseen-subjects
D=$(mktemp -d)
mkdir "$D/prefix"
cp "$E/labels.json" "$D/"
cp "$E/prefix/labels.json" "$D/prefix/"
python "$T/subject_sweep.py" "$DATA" "$BF" "$D" --binary "$CLI"
python "$T/subject_sweep.py" "$DATA" "$BF" "$D/prefix" --prefix --binary "$CLI"
python "$T/check_subject_sweep.py" "$DATA" "$BF" "$E"
python "$T/check_subject_sweep.py" "$DATA" "$BF" "$E/prefix" --prefix
```

## Pre-existing striped reduction candidate

The [three-stripe experiment](../answer-context/reductions/README.md)
predates this panel. We ran that same worker once at each width after
observing the production results. It matched both vLLM orders on all
512 first tokens at each width on each format. The candidate achieved
157 plain and 211 lead-in. Against the native controls it gained one
plain answer and lost two, gained four lead-in answers and lost two.
The union check therefore still exits 1. This assesses first-token
agreement only. Longer answers and performance need their own runs.

```sh
python "$T/post_reduction.py" "$CLI" "$D/striped" --build striped
python "$T/subject_sweep.py" "$DATA" "$BF" "$D" --candidate "$D/striped/bin/muxrt"
python "$T/subject_sweep.py" "$DATA" "$BF" "$D/prefix" --prefix --candidate "$D/striped/bin/muxrt"
python "$T/check_subject_sweep.py" "$DATA" "$BF" "$E" --candidate
python "$T/check_subject_sweep.py" "$DATA" "$BF" "$E/prefix" --prefix --candidate
```

## Installed BF16 profile

In a separate installation, set `bf16_post_norm` to `"striped"` and
`bf16_opening_limit` to `256` in `plugins/qk-norm/plugin.json`. Leave
`bf16_reduction` at `"auto"`. The scripts import with four sessions.
The installed worker matched the earlier striped candidate and both
vLLM orders on every first token in both formats at each width.
These are single replays on previously measured questions.
The `--profile` check verifies reproduction. The earlier loss of
correct answers versus the native control remains.

### Opening latency

With striped normalization held fixed, the same installed worker
ran four times at plan limits 128, 256, 256 and 128. Each run used
the 20 original plain bursts whose longest input had 129–256 tokens.
The isolated controls below average both runs for each limit.

| Maximum input | Last first token per burst, ms | Mean request TTFT, ms |
|---|---:|---:|
| 128 | 123.80 | 93.29 |
| 256 | 116.68 | 116.64 |

The first pair waited for the longer batch. Increasing the limit
did not consistently reduce the time to the last first token for
four equal-length prompts at 160–256 tokens. The default remains 128.
All 528 generated IDs matched across the four runs, including eight
tokens per prompt in three- and four-request boundary tests.

Use the same `D` as above with the control and candidate files.
Set `PROFILE` to the separate installation's CLI.

```sh
python "$T/subject_sweep.py" "$DATA" "$BF" "$D" --profile "$PROFILE"
python "$T/subject_sweep.py" "$DATA" "$BF" "$D/prefix" --prefix --profile "$PROFILE"
python "$T/check_subject_sweep.py" "$DATA" "$BF" "$E" --profile
python "$T/check_subject_sweep.py" "$DATA" "$BF" "$E/prefix" --prefix --profile
python "$T/subject_opening.py" "$DATA" "$BF" "$D/opening.json" --binary "$PROFILE"
python "$T/subject_opening.py" "$DATA" "$BF" "$E/opening.json"
```

### Multi-token regression on the existing panel

The installed profile from 1a0bf37a also ran the [64-answer regression](../answer-context/README.md)
with seed 51798421 and fresh vLLM controls. This is a previously studied
workload, separate from the 512 questions above. Each of 16 bursts
generated 64 tokens per request, at width four. Input throughput counts
time through the last first token, including sampling and delivery.
Subsequent throughput excludes tokens received before that boundary.

| Order | Engine | Input tok/s | Subsequent tok/s | Mean / p95 TTFT ms | Correct |
|---|---|---:|---:|---:|---:|
| 1 | vLLM | 5747.35 | 187.02 | 228.15 / 296.41 | 55 |
| 1 | MuxRT | 6071.92 | 231.42 | 174.69 / 284.47 | 56 |
| 2 | MuxRT | 6068.84 | 230.74 | 174.80 / 284.56 | 56 |
| 2 | vLLM | 5735.13 | 187.19 | 230.42 / 308.11 | 55 |

Both orders retained every vLLM success and added add/0. The prior
native control already had similar throughput. The comparison measures
the whole service relative to vLLM. It does not isolate a speedup from
these settings. The resident projection cache costs an extra 5252 MiB
over the native base layout. KV budgets match, total memory use can
differ. Neither cross-model transfer nor equal peak memory was tested.

```sh
python "$T/check_client_burst.py" "$E/stream" "$BF" bf16 --stream --seed 51798421
```
