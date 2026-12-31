#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gzip -dc ../mapped-promotion/native.jsonl.gz |jq -sc '.[0:3]|map([.token_ids,.logits])' |cmp - control.json
jq -en --slurpfile a control.json --slurpfile b shared.json '
    all([$a[0],$b[0]][]; length==3 and all(.[]; length==2 and all(.[]; length==16))) and
    [range(3) as $i|[range(16) as $j|select($a[0][$i][0][$j]!=$b[0][$i][0][$j])|$j]]==[[0,1],[4,9],[3]]'
jq -r '.sha256|(.requests+"  request"),(.control+"  control.trace"),(.trial+"  shared.trace")' drift.json |cmp - files.sha256
jq -e --arg hash "$(sha256sum <../pinned-preload/plan.json |cut -d' ' -f1)" \
    --slurpfile plan ../pinned-preload/plan.json '
    .sha256.plan==$hash and .width==8192 and
    .steps==[16,128,512|. as $n|range(16) as $j|
        {first_changed:1,phase:(if $j==0 then "prefill" else "decode" end),
         position:(if $j==0 then 0 else $n+$j-1 end)}] and
    (.phases|keys)==["decode","prefill"] and
    all(.phases|to_entries[]; .key as $k|.value|
        map(.op)==$plan[0].graph and .[0].changed==0 and .[1].changed>0 and
        all(.[]; .words==(if $k=="decode" then 45 else 3 end)*8192 and
            .changed>=0 and .changed<=.words and (.relative_l2|isfinite) and (.rmse|isfinite)))' drift.json
