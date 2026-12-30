#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq -e --slurpfile base ../routed-batches/a16.json '
    $base[0] as $old |
    .==($old|.allocation.fixed_per_layer=165|.allocation.host_expert_slots=3640|.allocation.host_mib=6911)
    and all([.,$old][]; .allocation as $a |
        $a.host_expert_slots+40*$a.fixed_per_layer==10240 and
        $a.host_mib==768+($a.host_expert_slots*$a.slot_bytes/1048576|ceil) and
        $a.expert_slots-40*$a.fixed_per_layer>=.routing.top_k)
    and .allocation.expert_slots-40*.allocation.fixed_per_layer==77' compact-plan.json >/dev/null
for arm in base1 compact1 compact2 base2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
    gzip -dc "$arm-resources.jsonl.gz" |
        jq -es --slurpfile trace <(gzip -dc "$arm.jsonl.gz") '
          select(length>1 and .[0].mono_ns<$trace[6].result.start_mono_ns and
            .[-1].mono_ns>=$trace[-1].result.start_mono_ns and
            (map(.root)|unique|length)==1 and any(.[];.vram>0)) |
          {samples:length,missing:map(select(.rss==null))|length,
           rss_mib:(map(.rss)|max/1048576),vram_mib:(map(.vram)|max/1048576),
           swap_mib:(map(.swap)|max/1048576)}' | cmp - "$arm-resources.json"
done
for arm in base compact;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc base1.jsonl.gz) '
          def results: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
          length==9 and results==($base[:9]|results)' >/dev/null
    jq -er '.[]|[.prompt_tokens,.device.idle_ns]|@tsv' "$arm-device.json" |
        cmp - <(awk '$2=="prefill"{time[$1]+=$5} END{for(n in time) printf "%d\t%.0f\n",n,time[n]}' "$arm-gaps.tsv"|sort -n)
    awk '$3=="before_expert_upload" {print $1,$2,$4;count++} END{if(count!=6) exit 1}' "$arm-gaps.tsv"
done
# All changes in prefill H2D bytes must be accounted for by whole slots.
for arm in base compact;do
    awk '$2=="prefill" && $3=="before_expert_upload"{print $1,$4}' "$arm-gaps.tsv" |
        paste - <(jq -r '.[]|"\(.prompt_tokens) \(.device.h2d.bytes)"' "$arm-device.json") |
        awk -v slot="$(jq .allocation.slot_bytes compact-plan.json)" '
          $1!=$3 || $4<$2*slot{exit 1}
          {print $1,$4-$2*slot}
          END{if(NR!=3)exit 1}'
done | awk 'NR<=3{ref[NR]=$0;next} $0!=ref[NR-3]{exit 1} END{if(NR!=6)exit 1}'
jq -e --slurpfile plan compact-plan.json '
    $plan[0].allocation as $a |
    .chunk==$a.chunk and .resident_mib["cpu:0"]==$a.host_mib and
    (.resident_mib["$device"]+.work_mib["$device"]+.session_mib["$device"])==$a.device_mib' inspected.json >/dev/null
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="compact/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
