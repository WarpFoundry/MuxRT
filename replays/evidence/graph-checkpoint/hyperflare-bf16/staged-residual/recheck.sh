#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
cmp local/host.sha256 ../rebuilt-cores/local/host.sha256
for n in 0.8 2 4; do
    cmp local/worker$n.sha256 local/worker4.sha256
    prior=../rebuilt-cores/local
    if [[ $n == 0.8 ]]; then prior=../resident-views; fi
    jq -es '
        def outputs: [.quality_sha,.timing_sha,.tokenizer,.rows,
            (.first,.repeat | map([.ids,.token_logprobs]))];
        all(.[]; (.rows|length)==384 and (.first|length)==30 and (.repeat|length)==30)
        and (.[0]|outputs)==(.[1]|outputs)
    ' "$prior/local$n.json" "local/local$n.json" >/dev/null
done
for choice in archive fresh; do
    args=()
    if [[ $choice == fresh ]]; then args=(--fresh ../rebuilt-cores); fi
    rc=0
    bash ../../../../benchmarks/decoder_panel/check-sequential.sh "${args[@]}" local >"$tmp/report" || rc=$?
    ((rc<2)) || exit 2
    cmp "$tmp/report" "$choice.json"
    jq -e --argjson rc "$rc" '.pass==($rc==0)' "$choice.json" >/dev/null
done
jq -e '.pass' fresh.json
