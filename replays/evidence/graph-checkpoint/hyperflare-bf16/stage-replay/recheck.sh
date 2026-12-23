#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
old=../direct-2b-4b
jq -es 'length==2 and (.[0].answers|length)==384 and .[0].invalid==0 and
    [.[0].answers[]|[.id,.token,.logprob]]==[.[1].rows[]|[.id,.token,.score]]' quality2.json "$old/local2.json"
jq -es 'length==2 and .[0].panel_sha256==.[1].timing_sha and
    ([.[0].samples[].local.ids[]]|length)==480 and
    [.[0].samples[].local]==(.[1].first|map(del(.arrival_ns)))' trace2.json "$old/local2.json"
for size in 2 4;do
    jq -es 'length==2 and (.[0].samples|length)==30 and
        [.[0].samples[].service_ns]==[.[1].first[]|.arrival_ns[-1]-.arrival_ns[0]]' "stages$size.json" "$old/local$size.json"
done
