#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in compact1 full1 full2 compact2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../routed-batches/density/adapt1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
for arm in full compact;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --arg arm "$arm" --slurpfile base <(gzip -dc full1.jsonl.gz) \
            --slurpfile device "$arm-device.json" --rawfile copies "$arm-copies.txt" '
        def outputs: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        . as $requests |
        ($copies|split("\n")|map(select(length>0)|split(" ")|map(tonumber))) as $events |
        length==9 and outputs==($base[:9]|outputs) and
        ($events|length)==(if $arm=="full" then 144 else 145 end) and
        all($events[]; length==3 and .[0]<.[1]) and
        (([range(9) as $n |
          $requests[$n].result as $r |
          ([0]+$r.arrival_ns|map(.+$r.start_mono_ns)) as $times |
          [range(16) as $i |
           [$events[]|select(.[0]>$times[$i] and .[1]<=$times[$i+1])|.[2]]] as $blocks |
          if all($blocks[]; if $arm=="full" then .==[993280] else .==[4096] or .==[4096,993280] end)
          then ($blocks|map(select(length==2))|length) else error("unexpected readout") end
        ]) as $counts |
        ($counts|add)==(if $arm=="full" then 0 else 1 end) and
        $counts[6:]==($device[0]|map(.device.full_score_fallbacks // 0)))' >/dev/null
done
jq -e --slurpfile ref ../routed-batches/density/resume.json \
    --arg worker "$(awk '$2=="hint/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[]; .full==.resumed)' resume.json >/dev/null
for arm in full compact;do
    awk '{count[$1]+=$2;sum[$1]+=$3} END{for(n in count) printf "%d %d %.0f\n",n,count[n],sum[n]}' \
        "$arm-kernels.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
done
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
done
jq -es --slurpfile ref <(gzip -dc ../routed-batches/density/questions.jsonl.gz) \
    'length==4 and .==$ref[:4]' top.jsonl >/dev/null
