#!/usr/bin/env bash
# Compare projection schedules with the frozen quality prompts. Each pass
# starts a fresh worker, warms with two requests, then visits every row.
set -euo pipefail
base=$(realpath -e "${1:?baseline host}")
candidate=$(realpath -e "${2:?candidate host}")
model=$(realpath -e "${3:?block checkpoint}")
panel=${4:?question panel}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
"$base" import "$model" "$work/a" --context-tokens 1024 >&2
"$candidate" import "$model" "$work/b" --context-tokens 1024 >&2
for file in config.json model.safetensors muxrt_model.json plugin.json; do
    cmp "$work/a/package/$file" "$work/b/package/$file"
done
name=$(jq -er .model "$work/a/package/muxrt_model.json")
sha() { sha256sum <"$1" | cut -d' ' -f1; }
jq -ce --arg name "$name" --arg sha "$(sha "$model/tokenizer.json")" '
    if .tokenizer!=$sha or (.rows|length)!=384 or (.rows|unique_by(.id)|length)!=384
    then error("invalid question panel") else .rows end
    | (.[0:2][],.[]) | {id:(.id|tostring),model:$name,task:"generate",trace:true,
        input:{input_ids:.tokens,max_new_tokens:1}}
' "$panel" >"$work/input"
for run in a1 b1 b2 a2; do
    # Time both workers with the same host binary and request order.
    MUXRT_MEASURE_WORKER_STEPS=1 "$base" stream "$work/${run%?}/deploy.json" --reuse \
        <"$work/input" >"$work/raw"
    jq -es --slurpfile requests "$work/input" '
        if length!=386 then error("incomplete run") else to_entries end
        | map(.key as $i | .value | ($requests[$i].input.input_ids|length) as $n
            | [.trace[] | select(.phase=="prefill")] as $chunks
            | [$chunks[].resources.generation_timing.steps[].device_stream_ns] as $ns
            | if (.ok.token_ids|length)!=1 or (.ok.token_ids[0]|type!="number" or .<0 or floor!=.) or $chunks[-1].resources.cached_tokens!=$n
                or ($ns|length)==0 or ($ns|length)!=($chunks|length) or any($ns[];type!="number" or .<=0)
              then error("bad prefill") else
                {id:$requests[$i].id,length:$n,token:.ok.token_ids[0],ns:($ns|add)} end)
        | .[2:]
    ' "$work/raw" >"$work/$run"
done
jq -es --arg panel "$(sha "$panel")" --arg a "$(sha "$work/a/package/worker")" \
    --arg b "$(sha "$work/b/package/worker")" --arg host "$(sha "$base")" '
    def stats: map(.ns) | sort | length as $n
        | {count:$n,median_ms:((.[($n/2|floor)]+.[(($n-1)/2|floor)])/2000000),
           mean_ms:(add/$n/1000000)};
    if (map(map(del(.ns)))|unique|length)!=1 then error("changed predictions") else
      {panel_sha256:$panel,host_sha256:$host,workers:{a:$a,b:$b},order:["a","b","b","a"],
       summaries:map({all:stats,complete:(map(select(.length%16==0))|stats),
                      partial:(map(select(.length%16!=0))|stats)}),
       samples:(transpose|map({id:.[0].id,length:.[0].length,token:.[0].token,ns:map(.ns)}))}
    end
' "$work"/{a1,b1,b2,a2}
