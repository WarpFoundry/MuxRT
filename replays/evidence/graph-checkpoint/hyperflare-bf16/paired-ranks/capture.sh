#!/usr/bin/env bash
# Untimed top-16 classifier diagnostics. Use a disposable instrumented runtime.
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
host=$(realpath -e "$1")
panels=$(realpath -e "$2")
model=$(realpath -e "$3")
n=$4
[[ $n == 2 || $n == 4 ]]
mkdir "$5"
out=$(realpath -e "$5")
cd "$here"
work=$(mktemp -d "$out/.capture.XXXXXXXX")
trap 'find "$work" -depth -delete' EXIT
jq -er '.checkpoints.pt2 | (.["config.json"], .["model.safetensors"], .["tokenizer.json"]) |
    select(test("^[a-f0-9]{64}$"))' "../fresh-panels-5ea78f6a/$n/questions/build.json" >"$work/expected"
(cd "$model" && sha256sum config.json model.safetensors tokenizer.json) | cut -d' ' -f1 >"$work/actual"
diff "$work/expected" "$work/actual"
MUXRT_RANKED="$work/top" MUXRT_RANK_REFERENCE="$work/ref" \
    bash ../final-scalar-row/score.sh "$host" "$model" "$panels" >"$work/$n.json.gz"
for f in top ref; do
    [[ $(wc -l <"$work/$f") == 768 ]]
    gzip -nc "$work/$f" >"$work/$n.$f.gz"
done
mv "$work"/*.gz "$out/"
