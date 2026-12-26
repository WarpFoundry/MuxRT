#!/usr/bin/env bash
# Replay each service trace against four predictors on identical observations.
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
sha256sum --quiet -c inputs.sha256
for n in 0.8 2 4; do
    jq -nes --arg model "$n" --slurpfile panel ../hyperflare-baseline/samples.json \
        --slurpfile shared "shared$n.jsonl" --slurpfile split "split$n.jsonl" '
        def forecast($mode):
            if length==0 then null
            elif $mode=="ema" or length<3 then
                reduce .[] as $x (null; if .==null then $x else .+($x-.)*0.2 end)
            else .[-5:]|sort| (length/2|floor) as $i | (.[$i]+.[(length-1)/2|floor])/2 end;
        def simulate($k; $split_key; $mode; $verify):
            (.[if $k==0 then 1 else 3 end].estimate != null) as $prewarmed | reduce to_entries[] as $row ({times:{},loss:[]};
                $row.key as $i | $row.value as $r |
                ($panel[0].samples[$i].prompt|length) as $width |
                (if $split_key then ($width|tostring) else "all" end) as $key |
                ((.times[$key] // [])|forecast($mode)) as $p |
                if $width!=[16,128,512][$i%3] or $panel[0].samples[$i].warmup!=($i<6)
                    or ($r.ms|type!="number" or .<=0) or ($r.ids|length)!=4
                then error("invalid trace")
                elif $verify and (($p==null)!=($r.estimate==null) or
                    ($p!=null and (($p-$r.estimate)|fabs)>1e-8)) then error("estimate mismatch at \($i)")
                else . end |
                if $i>=6 then .loss+=[(($r.ms-$p)|fabs)] else . end |
                if $i>0 or $prewarmed then .times[$key]+=[$r.ms] else . end)
            | .loss|add/length;
        if ($shared|length)!=30 or ($split|length)!=30 or ($shared|map(.ids))!=($split|map(.ids))
        then error("missing or divergent output") else
            [$shared,$split] | to_entries[] | .key as $k | .value |
            {model:$model,trace:["shared","split"][$k],
             shared_ema:simulate($k;false;"ema";false),shared_recent:simulate($k;false;"median";$k==0),
             split_ema:simulate($k;true;"ema";false),split_recent:simulate($k;true;"median";$k==1)}
        end' -c
done
