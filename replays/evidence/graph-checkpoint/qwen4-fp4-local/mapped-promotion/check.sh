#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 0 ]];then set -- "$(realpath -e "$1")";fi
cd "$(dirname "$0")"
base=../matrix-fanout
strip_time(){ jq -cS 'del(.elapsed_ms,.ms)'; }
gzip -dc native.jsonl.gz |strip_time |cmp - <(gzip -dc "$base"/{final,strict,live}.jsonl.gz|strip_time)
gzip -dc native.jsonl.gz |sed -n '46,87p' |
    jq -es --slurpfile requests <(bash ../matrix-history/inputs.sh) -f ../matrix-history/check-history.jq |
    jq -e 'length==42 and (map(.[2]*.[3])|add)==39482880'
gzip -dc "$base/final.jsonl.gz" native.jsonl.gz |sed -n '1,90p' |
    jq -es --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f ../matrix-prefill/speed.jq
gzip -dc native.jsonl.gz |tail -n +88 |jq -es -f ../joint-prefill/picks.jq |
    jq -e --slurpfile a ../gb206-replay/first-questions.json --slurpfile b ../gb206-replay/second-questions.json \
        --slurpfile labels ../routed-batches/questions-tokens.json -f retention.jq |cmp - retention.json
if [[ $# -gt 0 ]];then
    bash ../fanout-pairs/check.sh "$1" ../mapped-promotion/trial
    gzip -dc trial/pairs/jsonl.gz |jq -es --slurpfile base <(gzip -dc ../fanout-pairs/full/pairs/jsonl.gz) \
        -f service.jq |cmp - service.json
    bash exchanges.sh |cmp - exchanges.tsv
    awk -F '\t' 'NR==1{next}
      NR<=16{key[NR]=$2 FS $3;slots[NR]=$5;loads[NR]=$8;next}
      {i=NR-15;if(key[i]!=($2 FS $3) || slots[i]!=$5 || loads[i]!=$8+$5 || ($5>0 && $7<=0)) bad=1}
      END{if(bad || NR!=31)exit 1}' exchanges.tsv
fi
