#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/service"
cmp <(head -2 binaries.sha256) <(head -2 ../../expert-retention/service/binaries.sha256)
for name in base1 pin1 pin2 base2;do
    gzip -dc "$name.jsonl.gz" |jq -es \
        --slurpfile base <(gzip -dc ../../input-cache/inputs1.jsonl.gz) \
        --slurpfile panel ../../../hyperflare-baseline/samples.json \
        -f ../../routed-batches/timing.jq |cmp - "$name.json"
    gzip -dc "$name.jsonl.gz"|jq -es -f ../../request-pressure/pressure.jq |cmp - "$name-pressure.json"
done
gzip -dc {base,pin}{1,2}.jsonl.gz |jq -es -f ../../packed-scale/service.jq |cmp - paired.json
awk '/worker$/{if (n++ && prev!=$1)exit 1;prev=$1} END{if(n!=2)exit 1}' binaries.sha256
for variant in base pin;do
    test "$(awk -v v="$variant.json" '$2==v{print $1}' ../inputs.sha256)" = \
        "$(awk -v v="$variant-plugins/mixed-moe/plugin.json" '$2==v{print $1}' binaries.sha256)"
done
for run in base1 pin1 pin2 base2;do
    gzip -dc "$run.jsonl.gz" |jq -es -f ../memory.jq
done |cmp - sampled-mib.txt
