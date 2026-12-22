#!/usr/bin/env bash
# Compare an installed worker with an isolated capture build. Only the
# imported diagnostic deployment sees the output path.
set -euo pipefail
umask 077
host=$(realpath -e "${1:?host}")
checkpoint=${2:?block checkpoint}
panel=${3:?timing panel}
out=${4:?new output directory}
mkdir "$out"
out=$(realpath -e "$out")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
unset MUXRT_OPERANDS
"$host" import "$checkpoint" "$work/plain" --context-tokens 1024 >&2
cp -al "$work/plain" "$work/trace"
NVCC_PREPEND_FLAGS=-DMUXRT_CAPTURE_OPERANDS bash extensions/hybrid-cuda/build.sh "$work/plugins"
# Replace only the new directory entry, never write through a hard link.
mv -f "$work/plugins/gated-blocks/worker" "$work/trace/package/worker"
name=$(jq -er .model "$work/plain/package/muxrt_model.json")
for rows in 13 16 128 512; do
    jq -ce --arg model "$name" --argjson rows "$rows" '
        .samples[({ "13":9,"16":6,"128":7,"512":8 }[$rows|tostring])].prompt[:$rows] |
        if length!=$rows then error("panel too short") else
        {id:"probe",model:$model,task:"generate",input:{input_ids:.,max_new_tokens:1}} end
    ' "$panel" >"$work/input"
    "$host" stream "$work/plain/deploy.json" --reuse <"$work/input" >"$work/plain.json"
    MUXRT_OPERANDS="$out/$rows.bin" "$host" stream "$work/trace/deploy.json" --reuse \
        <"$work/input" >"$work/trace.json"
    test -s "$out/$rows.bin"
    cmp "$work/plain.json" "$work/trace.json"
    jq -e '.ok.token_ids|length==1' "$work/plain.json" >/dev/null
    jq -c --argjson rows "$rows" '{rows:$rows,selected:.ok.token_ids[0]}' "$work/plain.json"
done
(cd "$work"; sha256sum {plain,trace}/package/worker) >"$out/workers.sha256"
