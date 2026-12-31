#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
report(){
    jq -e --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile control ../grouped-strides/answers.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile mx ../mx-span/answers.json --slurpfile route ../routed-mma/answers.json \
        --slurpfile terminal <(gzip -dc ../vocabulary-rounding/terminal.json.gz) \
        -f report.jq "$1"
}
cmp verified.txt ../grouped-strides/verified.txt
gzip -dc results.jsonl.gz |jq -es -f picks.jq |cmp - picks.json
report picks.json | cmp - report.json
if report <(jq '.[0]=-1' picks.json) >/dev/null 2>&1;then exit 1;fi
jq -e --slurpfile plan ../input-cache/inputs.json '
    .sealed and .peak_mib==$plan[0].allocation.device_mib and
    .high_water_bytes<=.pool_limit_bytes and .pool_limit_bytes<=.peak_mib*1048576' pool.json >/dev/null
