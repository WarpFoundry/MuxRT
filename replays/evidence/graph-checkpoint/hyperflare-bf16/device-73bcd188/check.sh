#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
sha=$(sha256sum <../../hyperflare-baseline/samples.json | cut -d' ' -f1)
for n in 0.8 2 4; do
    jq -es --arg sha "$sha" --arg model "$n" '
        def verified:
            .source_sha256==$sha and (.samples|length)==30 and
            (.sampled_memory | .interval_ms==10 and
                ([.worker_samples,.worker_mib]|all(type=="number" and .>0 and .==floor))) and
            (.samples | to_entries | all(.key as $i | .value |
                .case==$i and .length==[16,128,512][$i%3] and .warmup==($i<6) and
                (.stream_ns|type=="number" and .>0 and .==floor) and
                (.id|type=="number" and .>=0 and .==floor))) and
            .medians_ms==(.samples | map(select(.warmup|not)) | group_by(.length) |
                map({length:.[0].length, ms:(map(.stream_ns)|sort|(.[3]+.[4])/2000000)}));
        if length==2 and all(verified) and (map([.samples[].id])|unique|length)==1
        then .[] | [$model, .medians_ms[].ms, .sampled_memory.worker_mib] | @tsv
        else error("invalid records or differing imports for "+$model) end
    ' -r "$n-pt2.json" "$n-onnx.json"
done

# Check first-token parity with the corresponding service runs.
for k in pt2 onnx; do
    for pass in first repeat; do
        jq -e --slurpfile d "0.8-$k.json" '[.samples[].local.ids[0]]==[$d[0].samples[].id]' \
            "../dual-panel-5ea78f6a/bundle/holdout/$k/$pass.json" >/dev/null
    done
    for n in 2 4; do
        dir=../fresh-panels-5ea78f6a
        if [[ $n == 4 ]]; then dir=../admission-4b-73bcd188; fi
        gzip -dc "$dir/$n/holdout/$k.json.gz" |
            jq -e --slurpfile d "$n-$k.json" '
                [.first[].ids[0]]==[$d[0].samples[].id] and
                [.repeat[].ids[0]]==[$d[0].samples[].id]' >/dev/null
    done
done
