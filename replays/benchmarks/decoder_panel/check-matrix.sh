#!/usr/bin/env bash
set -euo pipefail
host=$(realpath -e "$1")
client=$(realpath -e "$2")
model=$(realpath -e "$3")
ref=$(realpath -e "$4")
questions=$(realpath -e "$5")
original=$(realpath -e "$6")
mkdir "$7"
out=$(realpath "$7")
here=$(dirname "$(realpath "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
(cd "$model";sha256sum config.json tokenizer.json *.safetensors) > "$out/checkpoint.sha256"
jq -c --rawfile hashes "$out/checkpoint.sha256" '
  .local_source_sha256=($hashes|split("\n")|map(select(length>0)|split("  ")|{key:.[1],value:.[0]})|from_entries)
  | .samples |= map(.prompt |= map(1024+(.%45000)))
' "$ref" > "$work/inputs"
"$client" --prepare-quality "$original" "$model/tokenizer.json" "$questions" >"$work/panel"
for pass in first repeat;do
    "$client" --native "$host" "$model" "$work/inputs" >"$out/$pass.json"
done
jq -es 'length==2 and .[0].worker_sha256==.[1].worker_sha256 and
    (.[0].samples|length)==30 and ([.[0].samples[].ids]==[.[1].samples[].ids])' "$out"/{first,repeat}.json
bash "$here/quality.sh" "$host" "$model" "$work/panel" >"$out/quality.json"
jq '{total,correct,invalid}' "$out/quality.json"
