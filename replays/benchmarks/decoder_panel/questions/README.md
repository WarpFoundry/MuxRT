# Rebuild the Qwen3.5 and Qwen4 quality inputs

This standalone Rust tool reads the pinned [MMLU-Pro test split](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet)
and the tokenizer shared by the three Qwen3.5 text checkpoints. It checks
both SHA-256 digests before parsing. Cargo builds this tool outside the
runtime dependency graph. Run from the repository root with Rust, Bash,
gzip, jq and GNU coreutils.

```sh
tool=replays/benchmarks/decoder_panel/questions
tok="$HOME/models/Qwen3.5-0.8B/tokenizer.json"
bash "$tool/prepare.sh" test-00000-of-00001.parquet "$tok" new-inputs
bash "$tool/check.sh" test-00000-of-00001.parquet "$tok"
```

* `questions.json` reproduces the historical 384 questions byte for byte.
  The source fingerprint is the original prefixed panel recorded in
  agent-mix/channel. Each of six subjects supplies 64 prompts.
* `holdout.json` excludes the 2,944 distinct question IDs in seven earlier
  label files. Its source fingerprint identifies the sorted exclusion list.
  Only 61 history questions remained before length filtering. We froze
  60 history, 64 psychology and 65 each from business, economics, math
  and philosophy before collecting responses. Exclusion applies to the
  recorded IDs only. It gives no guarantee about training data.

Within each subject the tool orders candidates by SHA-256 of
`muxrt-w8-v1/ID`, rejects inputs longer than 1,023 tokens and uses the
same assistant prefix for both sets. One generated letter counts toward
accuracy. Each output has a pinned digest. The test checks the historical
capture fingerprint, holdout labels, disjoint IDs, rejection of wrong inputs
and refusal to overwrite an existing output. Keep the inputs local.

## Qwen4 FP4-Local

Use the original checkpoint’s pinned compatibility tokenizer. Its single
user turn has reasoning effort set to off, followed by the same answer
prefix as the earlier panel. The Rust builder checks both input and output
hashes. The two 384-question sets contain 768 distinct IDs. Keep the
generated inputs local.

```sh
bash "$tool/prepare.sh" test-00000-of-00001.parquet \
    "$CHECKPOINT/tokenizer-compat/tokenizer.json" q4-inputs
bash "$tool/score-q4.sh" q4-inputs/questions.json flare-dev.jsonl muxrt-dev.jsonl >dev.json
bash "$tool/score-q4.sh" q4-inputs/holdout.json flare-held.jsonl muxrt-held.jsonl >held.json
jq -es 'length==2 and all(.pass)' dev.json held.json
```

Generate exactly one greedy token without restricting the vocabulary.
For each engine, save one JSON object per question in panel order with
numeric `id`, the submitted `input_ids` array and returned `token_ids`
array. The scorer rejects missing rows, altered prompts and malformed
outputs. It reports the token and correctness per engine, total correct
and every lost question. Both splits must pass independently. A correct
new answer cannot compensate for losing another answer.

To collect the MuxRT side, use the same imported host and deployment
for each frozen panel. Each command starts a fresh worker, submits one
question at a time, and writes completed rows as JSON Lines. The scorer
requires the entire split. Keep the raw files outside version control.

```sh
bash "$tool/run-q4.sh" "$HOST" "$DEST" q4-inputs/questions.json >muxrt-dev.jsonl
bash "$tool/run-q4.sh" "$HOST" "$DEST" q4-inputs/holdout.json >muxrt-held.jsonl
```

For a separately authorized local Flare service, select the same model,
disable draft tokens and prefix reuse, then capture raw completions.
The command sends the frozen token IDs directly to loopback. Use one
service at a time on a memory-constrained GPU. The parser rejects mismatched
prompt lengths, cache reuse, proposed drafts and non-greedy top scores.
Before and after a strict panel the client verifies the [same service settings](../q4-speed/#reference-settings-and-counters) as the timing client. Keep stderr with the panel. The client releases answers only after the profile and counters pass both checks.
The parser fixture checks the response contract only. A live Flare run is
still required to establish interoperability and quality.

```sh
bash "$tool/check-flare-result.sh"
bash "$tool/run-q4-flare.sh" "$PORT" "$MODEL" q4-inputs/questions.json >flare-dev.jsonl
bash "$tool/run-q4-flare.sh" "$PORT" "$MODEL" q4-inputs/holdout.json >flare-held.jsonl
```

For two MuxRT plans on the same frozen split, use
`bash "$tool/compare-q4-plans.sh" PANEL.json CONTROL.jsonl CANDIDATE.jsonl`.
This reports gains, losses and changed incorrect answers separately.
A gain on one question cannot hide a loss on another. Only the independent
Flare comparison uses the release scorer.

### Signed FP4-Local sampling diagnostic

The strict runner checks the Flare model profile and draft limit before
submitting questions. The tested core fixes top-k at 20 and rejects
zero-draft startup. For this core, keep the entire sampled response and its
five highest raw scores in a separate diagnostic file. Use the same frozen
panel and the complete MuxRT response stream for that split.

```sh
bash "$tool/probe-flare-sampling.sh" "$PORT" "$PANEL" >probe.jsonl
bash "$tool/summarize-flare-probe.sh" "$PANEL" probe.jsonl "$MUXRT_RESPONSES"
```

The summary reports the sampled answer and highest raw score independently.
For equal top scores it picks the lowest token ID among the returned ties.
Each request must have one completion, zero prefix hits and zero drafts
offered. Neither stream is a matched greedy reference. Do not pass these
diagnostics to the release scorer.

Use the same sampled reference file to compare two native response streams.

```sh
bash "$tool/compare-flare-probes.sh" "$PANEL" probe.jsonl control.jsonl candidate.jsonl
```

`all` counts correct answers retained, lost or gained across the panel.
`reference_correct` restricts the same counts to items answered correctly
by the highest raw alternative. Its two subdivisions separate unique
winners from ties without excluding any items. `agreement` compares
token equality to the raw winner, including incorrect answers. Lost
agreement on an incorrect answer can accompany improved accuracy.
Only aggregate counts and source hashes leave the local scoring process.

### Compare five raw candidates

Run on a rebuilt mixed worker with the same frozen panel used by the
[Flare diagnostic](#signed-fp4-local-sampling-diagnostic). Keep ranked and
probe JSONL files private. This is an accuracy diagnostic. Scoring adds
work and must be requested symmetrically on timed comparisons.

```bash
bash run-q4.sh "$HOST" "$DEPLOYMENT" "$PANEL" --top-five >"$RANKED"
bash compare-top-five.sh "$PANEL" "$FLARE_PROBE" "$RANKED"
```

The candidate list uses the unfiltered distribution. The MuxRT request
still uses greedy sampling. Flare may sample an ID different from its
highest raw score. Both rankings resolve score ties by lower token ID.
Losses and gains are relative to that raw winner. The first five bins
of each winner histogram are ranks 1 through 5. The last bin counts
winners absent from the other engine's list. Shared-token histograms
use indices 0 through 5. Margins are the top two log probabilities
subtracted in rank order. A multiple of one eighth is a descriptive
property of the reported scores and cannot identify the internal dtype.
