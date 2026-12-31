#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp verified.txt ../first-mix/verified.txt
awk '
    NF!=2 || length($1)!=64 || $1!~/^[0-9a-f]+$/ || $2!~/^(ids|probe)\.(128|256|512)$/ || seen[$2]++ {exit 1}
    {h[$2]=$1}
    END{
        if(NR!=6)exit 1
        for(i=0;i<2;i++){
            a=i?"probe":"ids"
            if(h[a".128"]==h[a".256"] || h[a".256"]!=h[a".512"])exit 1
        }
    }' stages.sha256
awk '
    NF!=4 || $1!=(NR<=4?1024:2048) || $2!=(NR-1)%4 || $3<1 || $3>$1 || $4<$3 {exit 1}
    END{if(NR!=8)exit 1}' shapes.txt
awk '
    BEGIN{
        split("down injection silu merged silu_same_input merged_same_input",names)
        split("256 4 256 2048 256 2048",width)
    }
    {
        k=(NR-1)%6+1
        r=NR<=36?1024:2048
        trial=int((NR-1)/6)%2
        size=128*2^(int((NR-1)/12)%3)
        if(NF!=8 || $1!=(r==1024?"ids":"probe") || $2!=size ||
           $3!=(trial?"trial":"base") || $4!=names[k] || $5!=width[k]*r ||
           $6<0 || $6>$5 || $7<0 || $8<0)exit 1
        if((trial || k==5) && ($6 || $7 || $8))exit 1
        if(size==256) ref[r,trial,k]=$0
        if(size==512){sub(/ 512 /," 256 ");if($0!=ref[r,trial,k])exit 1}
    }
    END{if(NR!=72)exit 1}' results.txt
gzip -dc results.jsonl.gz |jq -es -f ../joint-prefill/picks.jq |cmp - picks.json
jq -n --slurpfile picks picks.json --slurpfile labels ../routed-batches/questions-tokens.json '
    [range(384) as $i | [$labels[0].rows[$i][0],$picks[0][$i]]]' |
    jq -ne --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile lengths ../matrix-routes/lengths.json \
        --slurpfile test /dev/stdin -f ../delta-tiles/panel.jq |cmp - panel.json
jq -e --slurpfile plan ../input-cache/inputs.json '
    .sealed and .peak_mib==$plan[0].allocation.device_mib and
    .high_water_bytes<=.pool_limit_bytes and .pool_limit_bytes<=.peak_mib*1048576' pool.json >/dev/null
