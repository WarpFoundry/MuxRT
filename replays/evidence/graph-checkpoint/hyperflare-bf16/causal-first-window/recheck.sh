#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
bash ../direct-2b-4b/prepare-client.sh "$work"
patch -s --fuzz=0 -o "$work/paired.go" "$work/solo.go" < paired.patch
sha256sum --quiet -c captures.sha256
for n in 0.8 2 4; do
    jq -e '.requests==175 and .changed==[] and .scores==[]' "$n/windows.json" >/dev/null
    jq -e '.requests==16 and .changed==[]' "$n/fragments.json" >/dev/null
    gzip -dc "$n/pairs.json.gz" | jq -ce -f compare.jq >"$work/pairs"
    gzip -dc "$n/direct.json.gz" >"$work/direct"
    gzip -dc "../graph-workspace/$n.json.gz" >"$work/prior"
    for k in pt2 onnx;do
        gzip -dc "$n/$k.json.gz" >"$work/$k"
        if [[ $n == 0.8 ]]; then
            ref=../dual-panel-5ea78f6a/bundle/paired
            jq '[.samples[].local]' "$ref/$k/first.json" >"$work/$k.ref"
            jq -r --arg k "$k" '.checkpoints[$k]|to_entries[]|"\(.value)  \($k)/\(.key)"' "$n/build.json" |
                sort | cmp - <(grep "  $k/" "$ref/sha256.txt"|grep -E '/(tokenizer.json|config.json|model.safetensors)$'|sort)
        else
            ref=../fresh-panels-5ea78f6a/$n/questions
            jq -se 'map([.execution,.checkpoints])|unique|length==1' "$ref/build.json" "$n/build.json" >/dev/null
            gzip -dc "$ref/$k.json.gz" | jq '.first' >"$work/$k.ref"
        fi
    done
    jq -ces --arg n "$n" '
        def answers: map([.ids,.token_logprobs]);
        def latency: [range(8;30;3) as $i|.[$i].arrival_ns[0]]|sort|(.[3]+.[4])/2000000;
        . as [$pairs,$direct,$prior,$pt,$onnx,$oldpt,$oldonnx] |
        if length!=7 or ($direct|length)!=2 or
           any(($direct[], $pt, $onnx);length!=30 or
               any(.[]; (.ids|length)!=16 or (.token_logprobs|length)!=16 or
                   (.arrival_ns|length)!=16 or .arrival_ns[0]<=0 or .arrival_ns!=([.arrival_ns[]]|sort))) or
           ([$prior[],$direct[]]|map(answers)|unique|length)!=1 or
           ([$pt,$onnx,$oldpt,$oldonnx]|map(answers)|unique|length)!=1
        then error("different output or invalid trace") else
           {size:$n,matched_positions:1920,paired:$pairs,ttft512_ms:{direct:($direct|map(latency)),pt2:($pt|latency),onnx:($onnx|latency)}} end
    ' "$work"/{pairs,direct,prior,pt2,onnx,pt2.ref,onnx.ref}
done
