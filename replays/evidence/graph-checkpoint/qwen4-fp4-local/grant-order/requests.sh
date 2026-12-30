#!/usr/bin/env bash
set -euo pipefail
panel=$(realpath -e "${1:?expected panel directory}")
cd "$(dirname "$0")"
for key in questions holdout;do
    case "$key" in
        questions) digest=1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775 ;;
        holdout) digest=ab3e4923a03042dbbf16e5277ff524b25309a1609759727f475ec18165a01dac ;;
    esac
    [[ $(sha256sum <"$panel/$key.json" | cut -d' ' -f1) == "$digest" ]]
done
for step in 127 32 7;do
    for split in questions holdout;do
        jq -c --arg split "$split" --argjson step "$step" \
            --slurpfile m "../routed-batches/density/$split.json" '
            ($m[0].repeated_misses|map(.id))+
              (if $split=="questions" then [393,212,220,355,602,670,379] else [] end) as $ids |
            .rows[]|select(.id as $id|$ids|index($id))|
            {split:$split,id,input_ids:.tokens,max_new_tokens:2,verify_recompute:true,step:$step}
        ' "$panel/$split.json"
    done
done
