#!/usr/bin/env bash
# Offline consistency only. Replay the native binaries to check the score bytes.
set -euo pipefail
cd "$(dirname "$0")"
gzip -dc ../mapped-promotion/native.jsonl.gz |tail -n +88 |jq -es -f ../joint-prefill/picks.jq |
    cmp - <(jq -s 'map(.[0])' ranks.jsonl)
sources=(--slurpfile a ../gb206-replay/first-questions.json --slurpfile b ../gb206-replay/second-questions.json
         --slurpfile labels ../routed-batches/questions-tokens.json)
jq -s 'map(.[0])' ranks.jsonl |jq "${sources[@]}" -f ../mapped-promotion/retention.jq |
    cmp - ../mapped-promotion/retention.json
jq -s "${sources[@]}" -f ranks.jq ranks.jsonl |cmp - summary.json
awk 'NF!=6 || $1!="order" || $3<=0 || $4<$5 || $5<=0 || $6>$5 {exit 1}
     NR==1 && ($2!="single" || $5!=$4 || $6!=0) {exit 1}
     NR==2 && ($2!="batch" || $6<=0) {exit 1}
     END {if (NR!=2) exit 1}' movement.txt
awk 'NR==1 {digest=$1}
     NF!=2 || length($1)!=64 || $1!~/^[0-9a-f]+$/ || $1!=digest || $2!=(NR==1?"control.bin":"trialbin.bin") {exit 1}
     END {if (NR!=2) exit 1}' scores.sha256
