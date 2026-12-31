#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for name in base candidate; do
    gzip -dc "$name.jsonl.gz" >"$tmp/$name"
    cmp "$name.pool" ../aligned-prefill/control.pool
    [[ $(cat "$name.bytes") == $((1080*248320*4)) ]]
    grep -Eq '^[a-f0-9]{64}  -$' "$name.sha"
done
cmp candidate.sha base.sha
cmp default.sha base.sha
cmp default.bytes base.bytes
cmp verified.txt ../aligned-prefill/verified.txt
cmp <(jq -c 'del(.elapsed_ms,.ms)' "$tmp/base") \
    <(gzip -dc ../restore-counts/results.jsonl.gz | jq -c 'del(.elapsed_ms,.ms)')
score(){
    jq -es --slurpfile base "$tmp/base" -f score.jq
}
score <"$tmp/candidate" |cmp - report.json
if jq -c '.host_restores.decode+=1' "$tmp/candidate" | score &>/dev/null; then exit 1; fi
if jq -c '.logits[0]+=0.001' "$tmp/candidate" | score &>/dev/null; then exit 1; fi
gzip -dc panel.jsonl.gz | jq -es --slurpfile base <(gzip -dc ../aligned-prefill/control.jsonl.gz) \
    -f panel.jq | cmp - panel.json
