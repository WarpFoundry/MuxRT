#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for trial in new1 old1 old2 new2;do
    cmp <(cut -d' ' -f1-4 "$trial.tsv") <(cut -d' ' -f1-4 old1.tsv)
    awk -v run="$trial" 'NF!=5 || $1!=NR || $5<=0{exit 1}
        {n+=$2;ms+=$5}
        END{if(NR!=9 || n!=127184)exit 1; printf "%s %d %.3f\n",run,n,ms}' "$trial.tsv"
done
for arm in fast final repeat;do
    gzip -dc "$arm.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq | cmp - "$arm-pressure.json"
    gzip -dc "$arm.jsonl.gz" | jq -es \
        --slurpfile base <(gzip -dc ../native-fp4/service.jsonl.gz) \
        --slurpfile panel ../../hyperflare-baseline/samples.json \
        -f ../routed-batches/timing.jq | cmp - "$arm.json"
done
cmp answers.json ../native-fp4/answers.json
cmp full.sha256 ../native-fp4/full.sha256
jq -e --arg worker "$(awk '$2=="combined/package/worker"{print $1}' binaries.sha256)" \
    --slurpfile ref ../native-fp4/resume.json '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    (.samples|length)==5 and all(.samples[];.full==.resumed)' resume.json >/dev/null
