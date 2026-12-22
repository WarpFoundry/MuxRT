#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp pt2.json.gz onnx.json.gz
for name in pt2 stable; do
    base=../aligned-service/aligned
    if [[ $name == stable ]];then base=stable;fi
    gzip -dc "$name.json.gz" | jq -e --slurpfile reference "$base/quality.json" '
        .panel_sha256==$reference[0].panel_sha256 and .requests==384 and
        .requests==(.samples|length) and
        [.samples[]|[.id,.first]]==[$reference[0].answers[]|[(.id|tostring),[.token,.logprob]]] and
        .changed==0 and all(.samples[]; .decode[0]==.replay[0]) and
        .scores_changed==([.samples[]|select(.decode[1]!=.replay[1])]|length)'
done
jq -es -f ../../../../benchmarks/decoder_panel/quality-regression.jq \
    ../aligned-service/aligned/quality.json stable/quality.json
