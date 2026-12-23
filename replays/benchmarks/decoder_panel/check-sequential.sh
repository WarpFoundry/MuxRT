#!/usr/bin/env bash
# Exit 0 for parity, 1 for a measured miss, 2 for invalid input.
set -euo pipefail
[[ $# == 1 ]] || { echo 'expected DIRECTORY with local2.json and local4.json' >&2; exit 2; }
input=$(realpath -e "$1") || exit 2
cd "$(dirname "$0")"
ref=../../evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b
reports=()
for size in 2 4; do
    pair=("$input/local$size.json" "$ref/peer$size.json")
    jq -se -f validate-sequential.jq "${pair[@]}" >/dev/null || exit 2
    # Reuse the exact median and answer retention rules of the original study.
    report=$(jq -se -f "$ref/solo.jq" "${pair[@]}" |
        jq -ce --arg model "Qwen3.5-${size}B" '
          {model:$model, correct:.local.forward, reference:.peer.forward, lost, gained,
           misses:[.matches[]|select(.first_ok==false or .decode_ok==false)],
           timings:.local.timings, reference_timings:.peer.timings}
          | .pass=((.lost|length)==0 and (.misses|length)==0)') || exit 2
    reports+=("$report")
done
matrix=$(printf '%s\n' "${reports[@]}" | jq -cs '{models:.,pass:all(.[];.pass)}') || exit 2
printf '%s\n' "$matrix"
jq -e '.pass' <<<"$matrix" >/dev/null
