#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq -e --slurpfile base ../dynamic-preload/preload.json '
    .allocation.input_cache_bytes==12537376768 and .allocation.host_mib==19340 and
    ((del(.allocation.input_cache_bytes)|.allocation.host_mib=7383)==$base[0])' inputs.json >/dev/null
for run in base1 inputs1 inputs2 base2;do
    gzip -dc "$run.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq |
        cmp - "$run-pressure.json"
    gzip -dc "$run.jsonl.gz" | jq -es \
        --slurpfile base <(gzip -dc ../native-fp4/service.jsonl.gz) \
        --slurpfile panel ../../hyperflare-baseline/samples.json \
        -f ../routed-batches/timing.jq | cmp - "$run.json"
done
gzip -dc {base,inputs}{1,2}.jsonl.gz | jq -es -f ../packed-scale/service.jq | cmp - service.json
cmp full.sha256 ../projection-span/full.sha256
jq -en --slurpfile answers answers.json --slurpfile dev ../routed-batches/questions-tokens.json \
    --slurpfile hold ../routed-batches/holdout-tokens.json '
    $answers[0]==(($dev[0].rows+$hold[0].rows)|map([.[0],.[3]]))' >/dev/null
jq '[.samples[]|{ok:.full},{partial:.first},{partial:.second},{ok:.resumed}]' resume.json |
    jq -e --arg model Qwen4-35B-A3B-FP4-Local --argjson scored true \
        --arg worker f69c1f97b341d6dc4d98ac6d57f457b4237022e68e3cfa5b919793de928f3992 \
        -f ../../../../benchmarks/decoder_panel/resume.jq | cmp - resume.json
cmp verified.txt ../vocabulary-rounding/verified.txt
