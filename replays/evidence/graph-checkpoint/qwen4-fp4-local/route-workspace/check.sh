#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for name in tile1 base1 queues1 queues2 base2;do
    cmp "$name.sha" ../expert-retention/base.sha
    gzip -dc "$name.log.gz" |sed -n '2p' | jq -e '
        .sealed and .high_water_bytes==14892503200 and .used_bytes<=.pool_limit_bytes' >/dev/null
    gzip -dc "$name.log.gz" |awk '/ at /{print $4}' |jq -sc -f ../warp-projections/timing.jq |cmp - "$name.json"
done
for name in base1 base2 queues1 queues2;do
    gzip -dc "$name.log.gz" |awk '/ at /{print $4}' |jq -sc '
    . as $t | range(90) as $i |
    (if $i<21 then $i*16 elif $i<45 then 336+$i-21 else 360+16*($i-45) end) as $j |
    {ms:(if $i>=21 and $i<45 then [$t[$j]] else [$t[$j],(range(1;16) as $k|$t[$j+$k]-$t[$j+$k-1])] end)}'
done |jq -es -f ../fanout-span/paired.jq |cmp - paired.json
jq -e '(.cases | map(.layer))==[0,19,39,0] and
    all(.cases[]; .relative_l2<0.001 and (.selected|length)==8) and
    .grouped_loads<.serial_loads' experts.json >/dev/null
