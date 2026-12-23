#!/usr/bin/env bash
# Rebuild both comparisons from the raw sequential streams.
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
panel=../../../../benchmarks/decoder_panel
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for n in 2 4; do
    old=../direct-2b-4b
    grep '  ./weights/' "$old/core$n.sha256" | cmp - "$n/weights.sha256"
    grep '  ./weights/' "$n/core.sha256" | cmp - "$n/weights.sha256"
    grep '  flare$' "$old/versions.sha256" | sed 's/  flare$/  peer/' | cmp - <(head -1 "$n/peer.identity")
    jq -es -f "$panel/validate-sequential.jq" "$old/local$n.json" "$n/peer$n.json" | cmp - "$n/drift.json"
    jq -es -f "$old/solo.jq" "$old/peer$n.json" "$n/peer$n.json" >/dev/null
    jq -es '
        . as [$a,$b] |
        {different_choices:([$a.rows,$b.rows]|transpose|map(select(.[0].token!=.[1].token)|.[0].id)),
         different_scores:([$a.rows,$b.rows]|transpose|map(select(.[0].score!=.[1].score))|length),
         different_generations:([$a.first,$b.first]|transpose|map(select(.[0].ids!=.[1].ids))|length)}
    ' "$old/peer$n.json" "$n/peer$n.json" | cmp - "$n/changes.json"
    cmp "local/worker$n.sha256" <(awk '$2=="v2-rt/plugins/hybrid/worker" {print $1"  -"}' ../partial-prefill/binaries.sha256)
done
cmp local/host.sha256 <(awk '$2=="v2-rt/bin/muxrt" {print $1"  -"}' ../partial-prefill/binaries.sha256)
for choice in archive fresh; do
    options=()
    if [[ $choice == fresh ]];then options=(--fresh .);fi
    rc=0
    bash "$panel/check-sequential.sh" "${options[@]}" local >"$tmp/result" || rc=$?
    ((rc<2)) || exit 2
    cmp "$tmp/result" "$choice.json"
    jq -e --argjson rc "$rc" '.pass==($rc==0)' "$choice.json" >/dev/null
done
jq -e '.pass' fresh.json
