#!/usr/bin/env bash
# Build outside the product workspace. Never replace existing question files.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected TEST.parquet TOKENIZER.json NEW_DIRECTORY' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
evidence=$(realpath -e "$here/../../../evidence/agent-mix")
out=$(realpath -m "$3")
[[ ! -e $out && ! -L $3 && -d $(dirname "$out") ]] || exit 2
work=$(mktemp -d "$(dirname "$out")/.questions.XXXXXXXX")
trap 'find "$work" -depth -delete' EXIT
mkdir "$work/out"
gzip -dc "$evidence/channel/labels.json.gz" >"$work/labels"
(
    cd "$evidence"
    gzip -dc half/held-labels.json.gz layer-trace/fresh-labels.json.gz joint-client/labels.json.gz
    cat "$work/labels" bf16-matrix/{next-subjects,unseen-subjects,unseen-subjects/prefix}/labels.json
) | jq -cs '[.[].rows[].id]|unique' >"$work/exclude"
build=(cargo run --quiet --locked --manifest-path "$here/Cargo.toml" -- "$1" "$2")
"${build[@]}" development "$work/labels" >"$work/out/questions.json"
"${build[@]}" holdout "$work/exclude" >"$work/out/holdout.json"
mv -Tn "$work/out" "$out"
[[ ! -d $work/out ]]
