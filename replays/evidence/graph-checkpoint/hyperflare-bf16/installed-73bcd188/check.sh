#!/usr/bin/env bash
# Check recorded continuations and the two-model run without a GPU.
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
b=../../../../benchmarks/decoder_panel
for n in 0.8 2 4; do
    ref=../fresh-panels-5ea78f6a/$n/questions/build.json
    if [[ $n == 0.8 ]]; then ref=../installed-5ea78f6a/manifest.json; fi
    jq -se 'length==2 and (map([.execution,.checkpoints])|unique|length)==1 and
        .[0].checkpoints.pt2==.[0].checkpoints.onnx' "manifest$n.json" "$ref" >/dev/null
    worker=$(jq -er .continuation.worker_sha256 "run$n.json")
    jq -c '.continuation.samples[]|{ok:.full},{partial:.first},{partial:.second},{ok:.resumed}' "run$n.json" |
        jq -es --arg model "$n" --arg worker "$worker" --argjson scored true -f "$b/resume.jq" |
        jq -e --slurpfile saved "run$n.json" 'del(.model)==$saved[0].continuation' >/dev/null
done
jq -se '.[0].execution==.[1].execution and .[0].checkpoint==.[1].checkpoints.pt2' single2.json manifest2.json >/dev/null
jq -se '
    . as [$small,$mid,$large,$life] |
    ([$small,$mid,$large]|map([.host_sha256,.continuation.worker_sha256])|unique|length)==1 and
    $small.imports==["pt2","onnx"] and $large.imports==$small.imports and
    $mid.imports==["pt2","onnx","single"] and
    $small.options=={prefill_tails:null,rounding:null} and
    $mid.options=={prefill_tails:[range(24)|"matrix"],rounding:"graph"} and
    $large.options=={prefill_tails:[range(32)|"mixer-matrix"],rounding:"graph"} and
    $life.progress[-1].cycles==300 and $life.resume.cancelled==["pt2","onnx"] and
    $life.resume.segments==[1,7,8] and ($life.worker_memory|length)==2 and
    all($life.worker_memory[];.samples>1 and .min_mib==.max_mib) and
    $life.isolated.input_ids==[range(16;32)] and
    $life.isolated.token_ids==[$small,$mid|.continuation.samples[0].full.token_ids]
' run0.8.json run2.json run4.json lifecycle.json
