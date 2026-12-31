#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --strict --check source.sha256
cmp <(head -2 initial.sha256) <(head -2 rounded.sha256)
rows(){ jq -R 'split(" ")|map(tonumber)' initial.txt rounded.txt; }
rows |jq -es -f stats.jq|cmp - stats.json
if rows |jq -s '.[4][4]+=1' |jq -e -f stats.jq >/dev/null 2>&1;then exit 1;fi
here=$PWD
cd ../joint-prefill
report(){
    jq -e --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile control ../grouped-strides/answers.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile mx ../mx-span/answers.json --slurpfile route ../routed-mma/answers.json \
        --slurpfile terminal <(gzip -dc ../vocabulary-rounding/terminal.json.gz) \
        -f report.jq "$1"
}
picks=$(gzip -dc "$here/candidate.jsonl.gz"|jq -es -f picks.jq)
report <(echo "$picks") |jq -e '{reference_both,control:.scores.control,trial:.scores.joint}' |cmp - "$here/candidate.json"
cd "$here"
bash quality.sh|cmp - quality.json
stable(){ gzip -dc "$1.jsonl.gz"|jq -c 'del(.ms,.elapsed_ms)'; }
stable speed1|cmp - <(stable speed2)
gzip -dc speed{1,2}.jsonl.gz |jq -es --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) \
    -f ../matrix-prefill/speed.jq |cmp - speed.json
