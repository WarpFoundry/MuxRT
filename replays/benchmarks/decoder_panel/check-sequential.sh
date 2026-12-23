#!/usr/bin/env bash
# Exit 0 for parity, 1 for a measured miss, 2 for invalid input.
set -euo pipefail
fresh=
if [[ $# == 3 && $1 == --fresh ]]; then
    fresh=$(realpath -e "$2") || exit 2
    shift 2
fi
[[ $# == 1 ]] || { echo 'expected [--fresh REFERENCE_ROOT] DIRECTORY with local2.json and local4.json' >&2; exit 2; }
input=$(realpath -e "$1") || exit 2
cd "$(dirname "$0")"
ref=../../evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b
reports=()
for size in 2 4; do
    pair=("$input/local$size.json" "$ref/peer$size.json")
    if [[ -n $fresh ]]; then
        archived=$(jq -se -f "$ref/solo.jq" "${pair[@]}" | jq -ce .lost) || exit 2
        pair[1]="$fresh/$size/peer$size.json"
    fi
    drift=$(jq -cse -f validate-sequential.jq "${pair[@]}") || exit 2
    # Reuse the exact median and answer retention rules of the original study.
    report=$(jq -se -f "$ref/solo.jq" "${pair[@]}" |
        jq -ce --arg model "Qwen3.5-${size}B" --argjson drift "$drift" '
          {model:$model, correct:.local.forward, reference:.peer.forward, lost, gained,
           score_drift:$drift, scores_stable:all($drift[]; .questions==[] and .timing_cases==[]),
           misses:[.matches[]|select(.first_ok==false or .decode_ok==false)],
           timings:.local.timings, reference_timings:.peer.timings}
          | .pass=((.lost|length)==0 and (.misses|length)==0)') || exit 2
    if [[ -n $fresh ]]; then
        report=$(jq -ce --argjson prior "$archived" '
            .archived_lost=$prior | .pass=(.pass and .scores_stable and ($prior|length)==0)
        ' <<<"$report") || exit 2
    fi
    reports+=("$report")
done
matrix=$(printf '%s\n' "${reports[@]}" | jq -cs '
    {models:.,pass:all(.[];.pass),scores_stable:all(.[];.scores_stable)}') || exit 2
printf '%s\n' "$matrix"
jq -e '.pass' <<<"$matrix" >/dev/null
