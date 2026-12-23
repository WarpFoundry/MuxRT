# Rebuild the Qwen3.5 quality inputs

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
