#!/usr/bin/env bash
# Exercise the installed host separately for each independently lowered graph.
set -euo pipefail
[[ $# == 3 || $# == 5 ]] || { echo "expected HOST PAIR BUILD_JSON [SINGLE BUILD_JSON]" >&2; exit 2; }
host=$(realpath -e "$1")
pair=$(realpath -e "$2")
build=$(realpath -e "$3")
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE=$work/cache
jq -se --argjson install true -f "$here/graph-schedule.jq" "$build" "$pair/pt2/config.json" >"$work/options"
jq -r '.checkpoints.pt2|to_entries[]|"\(.value)  \(.key)"' "$build" >"$work/manifest"
kinds=(pt2 onnx)
if [[ $# == 5 ]]; then
    single=$(realpath -e "$4")
    jq -se 'length==2 and (.[1].exports|keys)==["decoder.onnx","decoder.pt2"] and
        all(.[1].exports[];type=="string" and test("^[0-9a-f]{64}$")) and
        .[0].checkpoints.pt2==.[1].checkpoint and
        (.[0]|has("execution"))==(.[1]|has("execution")) and .[0].execution==.[1].execution' "$build" "$5" >/dev/null ||
        { echo "single bundle manifest does not match the paired build" >&2; exit 1; }
    kinds+=(single)
fi
for kind in "${kinds[@]}"; do
    path=$pair/$kind
    if [[ $kind == single ]]; then path=$single; fi
    (cd "$path"; sha256sum --quiet -c "$work/manifest")
    "$host" import "$path" "$work/$kind" --context-tokens 1024 --max-sessions 2 >&2
    jq -e --slurpfile required "$work/options" '
        .targets.cuda | .context==1024 and .max_sessions==2 and
        (.worker_options | {prefill_tails,rounding})==$required[0]' "$work/$kind/package/muxrt_model.json" >/dev/null
    # Model labels come from directory basenames. Compare everything else,
    # including the worker digest, every prefix position and every score.
    bash "$here/check-resume.sh" "$host" "$work/$kind" --scores |
        jq -e 'del(.model)' >"$work/$kind.json"
    if [[ $kind != pt2 ]]; then cmp "$work/pt2.json" "$work/$kind.json" >&2; fi
done
jq -n --slurpfile report "$work/pt2.json" --slurpfile options "$work/options" \
    --arg host "$(sha256sum <"$host" | cut -d' ' -f1)" --args \
    '{host_sha256:$host,imports:$ARGS.positional,options:$options[0],continuation:$report[0]}' "${kinds[@]}"
