#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
panel=../../../../benchmarks/decoder_panel
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
jq -s . current.json ../scored-resume/{SmolLM2-135M-Instruct,Qwen3-0.6B}-scored.json >"$work/refs"
jq '.[0:1]+(.[1:]|reverse)' "$work/refs" >"$work/reverse"
jq -e --slurpfile prior ../scored-resume/Qwen4-scored.json '
    .samples==$prior[0].samples and all(.samples[];.full==.resumed)
' current.json >/dev/null
for i in trio1 trio2 capped evicted;do
    gzip -dc "$i.jsonl.gz" >"$work/events"
    gzip -dc "$i-resources.jsonl.gz" |jq -es --arg run "$i" '
        {run:$run,samples:length,peak_mib:(map(.vram)|max/1048576),
         three_workers:map(select(([.processes[]|select(.vram>0)]|length)==3))|length}
        |select(.samples>0 and (($run|startswith("trio")|not) or .three_workers>0))'
    jq -es --slurpfile p placement.json --slurpfile b "$work/refs" '
        all(.[]; .plan==null or (.plan as $id|any($p[0].plans[];.id==$id))) and
        all($b[0][]; . as $r|any($p[0].plans[];.model==$r.model and .worker_sha256==$r.worker_sha256))
    ' "$work/events" >/dev/null
    if [[ $i == trio* ]];then
        order=refs
        if [[ $i == trio2 ]];then order=reverse;fi
        jq -es --slurpfile baseline "$work/$order" -f "$panel/coexist.jq" "$work/events"
        continue
    fi
    jq -es --arg run "$i" --slurpfile b "$work/refs" '
        . as $events | $b[0] as $refs |
        length==5 and all(range(5); . as $j |
            $refs[[1,2,0,1,2][$j]] as $r | $events[$j] |
            .id==("probe/"+$r.model) and (.plan|startswith($r.model+"@")) and
            (if $j==2 and $run=="capped" then
               .error_kind=="launch_capacity_denied" and .ok==null and
               .needed_mib==11775 and .available_mib==10089 and .shortfall_mib==1686
             else .error==null and .ok.token_ids==$r.samples[0].full.token_ids and
               .ok.token_logprobs==$r.samples[0].full.token_logprobs end)) and
        ($run=="capped" or
          (.[2].instance_lifecycle[.[1].plan].last_unload.released_reservation_mib["cuda:GPU-0"]==2085 and
           .[4].instance_lifecycle[.[2].plan].last_unload.released_reservation_mib["cuda:GPU-0"]==11775))
    ' "$work/events"
done
