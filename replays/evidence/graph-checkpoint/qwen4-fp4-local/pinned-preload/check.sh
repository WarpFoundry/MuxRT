#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq '.allocation.pinned_expert_slots=.allocation.host_expert_slots' ../input-cache/inputs.json |cmp - plan.json
jq -e '.allocation | .pinned_expert_slots*.slot_bytes==6936330240 and .host_mib==19340 and .device_mib==14848' plan.json >/dev/null
for name in pin1 base1 base2 pin2;do
    cmp "$name.sha" ../expert-retention/base.sha
    pinned=0
    if [[ $name == pin* ]];then pinned=6936330240;fi
    gzip -dc "$name.log.gz" |grep "^Host pinned " |cmp - <(echo "Host pinned $pinned total 6936330240")
    gzip -dc "$name.log.gz" |sed -n '2p' | jq -e '
        .sealed and .high_water_bytes==14892503200 and .used_bytes<=.pool_limit_bytes' >/dev/null
    gzip -dc "$name.log.gz" |awk '/ at /{print $4}' |jq -sc -f ../warp-projections/timing.jq |cmp - "$name.json"
done
for name in base1 base2 pin1 pin2;do
    gzip -dc "$name.log.gz" |awk '/ at /{print $4}' |jq -sc '
    . as $t | range(90) as $i |
    (if $i<21 then $i*16 elif $i<45 then 336+$i-21 else 360+16*($i-45) end) as $j |
    {ms:(if $i>=21 and $i<45 then [$t[$j]] else [$t[$j],(range(1;16) as $k|$t[$j+$k]-$t[$j+$k-1])] end)}'
done |jq -es -f ../fanout-span/paired.jq |cmp - paired.json
