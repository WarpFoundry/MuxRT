#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp verified.txt ../grouped-strides/verified.txt
for set in '' 2;do
    rows=8
    if [[ $set == 2 ]];then rows=16;fi
    awk -v rows="$rows" '
        NF!=5 || $1<0 || $1>=rows || $2<0 || $2>=128 || $3<0 || $3>=4 ||
            $4<0 || $4>=2048 || ($5!=1 && $5!=-1) || seen[$1,$2,$3,$4]++ {exit 1}
        {if(!row[$1,$2,$3]++) groups[$1]++;total[$1]++}
        END{for(i=0;i<rows;i++)print i,groups[i]+0,total[i]+0,(total[i]?1:0)}' "n$set.delta" |
        cmp - <(awk 'NR>1{print $1,$8,$9,$10}' "n$set.txt")
    for arm in n t;do
        awk -v rows="$rows" -v mode="$arm" '
            NR==1{if($0!="gain 0 0 0")exit 1;next}
            NF!=10 || $1!=NR-2 || $2 || $3 || $4 || $5 || $6 || $7 {exit 1}
            $8<0 || $8>512 || $9<$8 || $9>1048576 || $10<0 || $10>1 {exit 1}
            {groups+=$8;diff+=$9;peak=($10>peak?$10:peak)}
            END{if(NR!=rows+1)exit 1;print mode,rows,groups+0,diff+0,peak+0}' "$arm$set.txt"
    done
    awk -v ref="f$set" -v trial="t$set" -v control="n$set" '
        {hash[$2]=$1}
        END{if(!hash[ref] || !hash[control] || hash[trial]!=hash[ref] || hash[control]==hash[ref])exit 1}' replay.sha256
done
gzip -dc results.jsonl.gz |jq -es -f ../joint-prefill/picks.jq |cmp - picks.json
jq -n --slurpfile picks picks.json --slurpfile labels ../routed-batches/questions-tokens.json '
    [range(384) as $i | [$labels[0].rows[$i][0],$picks[0][$i]]]' |
    jq -ne --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile lengths ../matrix-routes/lengths.json \
        --slurpfile test /dev/stdin -f ../delta-tiles/panel.jq |cmp - panel.json
