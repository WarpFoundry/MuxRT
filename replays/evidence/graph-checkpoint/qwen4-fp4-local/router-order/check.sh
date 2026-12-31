#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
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
for trial in tie full matrix;do
    picks=$(gzip -dc "$here/$trial.jsonl.gz" |jq -es -f picks.jq)
    report <(echo "$picks") |
        jq -e '{reference_both,control:.scores.control,trial:.scores.joint}' |cmp - "$here/$trial.json"
done
cd "$here"
awk 'NF!=15 || $1!=int((NR-1)/2) || $2!=(NR-1)%2 || $11 || $7 || (!$2 && ($6 || $12 || $14)){exit 1}
{for(i=3;i<=15;i++)s[$2,i]+=$i}
END{if(NR!=32)exit 1;for(j=0;j<2;j++){printf "%d",j;for(i=3;i<=15;i++)printf " %d",s[j,i];print ""}}' results.txt |cmp - totals.txt
bash summary.sh |cmp - summary.json
