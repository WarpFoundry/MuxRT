#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq -es --slurpfile dev ../routed-batches/questions-tokens.json \
       --slurpfile hold ../routed-batches/holdout-tokens.json \
       --slurpfile md ../routed-batches/density/questions.json \
       --slurpfile mh ../routed-batches/density/holdout.json '
    def ids($src): $src[0].repeated_misses|map(.id);
    def expected($src;$which;$selection):
        [$src[0].rows[]|select(.[0] as $id|$selection|index($id))|[$which,.[0],.[3]]];
    (expected($dev;"questions";ids($md)+[393,212,220,355,602,670,379])+
     expected($hold;"holdout";ids($mh))) as $ref |
    if ($ref|length)!=29 or length!=87 or
       any(.[];.verified_positions!=2 or .verified_width!=248320 or
           (.length|type!="number" or .<1 or .>512 or floor!=.) or
           any(.token_ids[];type!="number" or .<0 or .>=248320 or floor!=.) or
           (.token_ids|length)!=2 or (.logits|length)!=2 or
           any(.logits[];type!="number" or (isfinite|not)))
    then error("incomplete score comparison") else . end |
    . as $all |
    [127,32,7] | map(. as $s | [$all[]|select(.step==$s)] |
        if map([.split,.id,.token_ids[0]])!=$ref or
           map([.length,.token_ids,.logits])!=($all[:29]|map([.length,.token_ids,.logits]))
        then error("answer or score drift") else
           {step:$s,prompts:length,split_prompts:map(select(.length>$s))|length,
            compared_logits:map(.verified_width*.verified_positions)|add}
        end)' results.jsonl
jq -cs --slurpfile dev ../routed-batches/questions-tokens.json \
       --slurpfile hold ../routed-batches/holdout-tokens.json \
       --slurpfile md ../routed-batches/density/questions.json \
       --slurpfile mh ../routed-batches/density/holdout.json \
       -f rounding.jq results.jsonl | cmp - rounding.jsonl
jq -e --slurpfile plan ../routed-batches/a16.json '
    .sealed and .backend=="cuda-private-async" and
    .peak_mib==$plan[0].allocation.device_mib and .driver_mib<=.peak_mib and
    .used_bytes>0 and .used_bytes<=.backed_bytes and .backed_bytes==.pool_limit_bytes' pool.json >/dev/null
