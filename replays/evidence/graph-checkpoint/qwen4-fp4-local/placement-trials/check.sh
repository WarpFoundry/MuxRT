#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
compare() {
    local arm=$1
    bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
        <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc "$arm-five.jsonl.gz") |
        cmp - "$arm-five.json"
    jq -ne --argjson changed "$2" --argjson scores "$3" \
        --slurpfile old <(gzip -dc ../device-routing/single-five.jsonl.gz) \
        --slurpfile new <(gzip -dc "$arm-five.jsonl.gz") '
        def inputs: map([.round,.sample,.warmup,.prompt]);
        def ids: map(.result.ids[]);
        def scores: map(.result.token_logprobs[]);
        def delta($a;$b): [range(720) | select($a[.]!=$b[.])] | length;
        all([$old,$new][]; length==45 and all(.[]; (.result.ids|length)==16 and
            (.result.token_logprobs|length)==16)) and ($old|inputs)==($new|inputs)
        and delta(($old|ids);($new|ids))==$changed
        and delta(($old|scores);($new|scores))==$scores'
}
compare mat 280 720
jq -e '.cases==192 and (.max_relative_l2|length)==3 and all(.max_relative_l2[]; .>=0 and .<0.0001)' mat-mma.json
compare first 0 0
for entry in single:5696.32 first:3875.66; do
    folder=.
    if [[ $entry == single:* ]]; then folder=../device-routing; fi
    gzip -dc "$folder/${entry%:*}-five-resources.jsonl.gz" |
        jq -es --argjson mib "${entry#*:}" '(map(.rss)|max/1048576*100|round)==($mib*100|round)'
done
