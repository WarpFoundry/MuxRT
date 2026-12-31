#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
awk '{
    i=NR-1
    f=i==0?86:i==1?77:i==2?0:i==79?221:i==80?77:i%2?86:85
    if (NF!=5 || $1!="residual" || $2!=i || $3<=prev || $4!=f || $5<1) exit 1
    prev=$3
} END{if (NR!=81)exit 1}' nodes.txt
jq -es --slurpfile ref reference.jsonl '
    length==7 and ($ref|length)==7 and
    all($ref[]; (.tokens|length)==1 and (.top_logprobs[0]|length)==5) and
    (. as $out|[range(7) as $i|select($ref[$i].tokens[0]!=("token_id:"+($out[$i][0]|tostring)))|$i]==[2])' muxrt.jsonl
jq -e --arg plan "$(sha256sum <../pinned-preload/plan.json|cut -d" " -f1)" \
    --slurpfile p ../pinned-preload/plan.json '
    .observers==["flare-gb206-prefill128",null] and .sha256.plan==$plan and .width==8192 and
    (.steps|length)==7 and all(.steps[]; .first_changed==0 and .phase=="prefill" and .position==0) and
    (.phases|keys)==["prefill"] and (.phases.prefill|map(.op))==$p[0].graph and
    .phases.prefill[0].changed==12230 and .phases.prefill[-1].changed==56899 and
    all(.phases.prefill[];.words==57344 and .changed>0 and .changed<=.words and
        (.relative_l2|isfinite) and (.rmse|isfinite))' report.json
jq -r '.sha256|(.requests+"  request"),(.trial+"  control.trace"),(.control+"  reference.trace")' report.json |
    cmp - <(head -3 files.sha256)
awk 'NR==4{d=$1} NR==5 && d!=$1{exit 1} END{if(NR!=5)exit 1}' files.sha256
