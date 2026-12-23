#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected TEST.parquet TOKENIZER.json' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
root=$(realpath "$here/../../../evidence/graph-checkpoint/hyperflare-bf16")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
bash "$here/prepare.sh" "$1" "$2" "$tmp/out"
hash=$(awk '$2=="questions.json"{print $1}' "$root/direct-2b-4b/panels.sha256")
test "$(sha256sum <"$tmp/out/questions.json"|cut -d' ' -f1)" = "$hash"
jq -e --arg sha "$(sha256sum <"$tmp/out/holdout.json"|cut -d' ' -f1)" \
    --slurpfile labels "$root/holdout-5ea78f6a/labels.json" \
    --slurpfile dev "$tmp/out/questions.json" '
    .panel_sha256=$sha | .rows|=map(.length=(.tokens|length)|del(.tokens)) |
    .==$labels[0] and ([.rows[].id,$dev[0].rows[].id]|unique|length)==768
' "$tmp/out/holdout.json" >/dev/null
if bash "$here/prepare.sh" "$1" "$2" "$tmp/out"; then exit 1; fi
for inputs in data tokenizer; do
    data=$1 tokenizer=$2
    printf -v "$inputs" '%s' /dev/null
    if bash "$here/prepare.sh" "$data" "$tokenizer" "$tmp/bad" 2>"$tmp/log"; then exit 1; fi
    grep -q 'tokenizer or test split digest mismatch' "$tmp/log"
    [[ ! -e "$tmp/bad" ]]
done
