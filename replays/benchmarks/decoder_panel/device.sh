#!/usr/bin/env bash
# Isolated stream intervals for prefill including logits and greedy selection.
set -euo pipefail
budget=()
if [[ ${1:-} == --base-only ]]; then budget=(--base-only); shift; fi
host=$(realpath -e "${1:?muxrt executable}")
checkpoint=${2:?checkpoint}
panel=${3:?samples.json}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
"$host" import "$checkpoint" "$work/model" --context-tokens 1024 --max-sessions "${4:-1}" >&2
if ((${#budget[@]})); then
    bash "$(dirname "$(realpath -e "$0")")/base-budget.sh" "$host" "$work/model" >&2
fi
name=$(jq -er .model "$work/model/package/muxrt_model.json")
jq -ce --arg name "$name" '
    .samples | if length!=30 then error("expected 30 prompts") else . end |
    to_entries[] | .key as $i | .value as $sample |
    if ($sample.prompt|length)!=[16,128,512][$i%3] or $sample.warmup!=($i<6)
    then error("unexpected prompt order") else
      {id:($i|tostring),model:$name,task:"generate",trace:true,
       input:{input_ids:$sample.prompt,max_new_tokens:1}}
    end
' "$panel" >"$work/requests"
run() {
    MUXRT_MEASURE_WORKER_STEPS=$1 PATH=$(dirname "$host") "$host" stream \
        "$work/model/deploy.json" --reuse <"$work/requests"
}
run 0 >"$work/base"
run 1 >"$work/traced"
jq -es --slurpfile base "$work/base" --arg sha "$(sha256sum "$panel" | cut -d' ' -f1)" '
  if length!=30 or ($base|length)!=30 or map(.ok)!=($base|map(.ok))
     or any($base[].trace[]; .resources.generation_timing!=null)
  then error("unstable generation or instrumentation enabled by default") else . end |
  to_entries | map(.key as $i | .value as $v | [16,128,512][$i%3] as $n |
    [$v.trace[]|select(.phase=="prefill")] as $rows |
    if ($v.ok.token_ids|length)!=1 or $rows[-1].resources.cached_tokens!=$n or
       any($rows[];.resources.generation_timing |
            .width!=1 or (.steps|length)!=1 or
            (.steps[0].device_stream_ns|type!="number" or .<=0))
    then error("missing device interval") else
      {case:$i,length:$n,warmup:($i<6),id:$v.ok.token_ids[0],
       stream_ns:($rows|map(.resources.generation_timing.steps[0].device_stream_ns)|add)}
    end) |
  {source_sha256:$sha,samples:.,medians_ms:(map(select(.warmup|not))|group_by(.length)|
      map({length:.[0].length,ms:(map(.stream_ns)|sort|(.[3]+.[4])/2000000)}))}
' "$work/traced"
