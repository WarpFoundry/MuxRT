#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
report(){
    jq -ne --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile lengths ../matrix-routes/lengths.json \
        --slurpfile test "$1" -f ../delta-tiles/panel.jq
}
report answers.json | cmp - panel.json
if report <(jq 'reverse' answers.json) >/dev/null 2>&1;then exit 1;fi
if report <(jq '.[0][1]=-1' answers.json) >/dev/null 2>&1;then exit 1;fi
bash matches.sh | cmp - matches.json
bash reference.sh | cmp - reference.tsv
for mode in control trial;do
    waves=waves.tsv
    device=device.json
    if [[ $mode == control ]];then
        waves=../projection-span/final.tsv
        device=../projection-span/final.json
    fi
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c)printf "%d %d %.0f\n",n,c[n],t[n]}' "$waves" | sort -n |
        cmp - <(jq -r '.[]|[.prompt_tokens,.device.kernels,.device.kernel_sum_ns]|@tsv' "$device"|tr '\t' ' '|sort -n)
    awk -v mode="$mode" '{
        k=$1" "$2
        total[k]+=$5
        if($3~/mx_span|mx_tile|mx_activation/ || ($3~/EncodingE2E/ && $3~/joint_tile|channel_tile|joint_project|tile_dot/))
            dense[k]+=$5
        if($3~/mx_span/) cnt[k]+=$4
    } END{for(k in total)printf "%s %s %d %.3f %.3f\n",mode,k,cnt[k],dense[k]/1e6,total[k]/1e6}' "$waves" | sort -k2n -k3
done
