#!/usr/bin/env bash
# Serial diagnostic. Compare instrumented turns against a separate timed run.
set -euo pipefail
host=$(realpath -e "${1:?muxrt}")
dep=$(realpath -e "${2:?import directory}")
ref=${3:?samples.json}
timed=${4:?timing.json}
jq -e --arg sha "$(sha256sum "$ref" | cut -d' ' -f1)" '
    .panel_sha256==$sha and .mode=="timing" and .greedy_verified and
    (.samples|length)==30 and all(.samples|to_entries[];
      .value.case==.key and .value.length==[16,128,512][.key%3] and
      .value.warmup==(.key<6) and (.value.local.arrival_ns|length)==16)
' "$timed" >/dev/null
d=$(mktemp -d)
trap 'find "$d" -depth -delete' EXIT
name=$(jq -r .model "$dep/package/muxrt_model.json")
coproc SERVICE { MUXRT_MEASURE_WORKER_STEPS=1 "$host" run "$dep/deploy.json"; }
pid=$SERVICE_PID
writer=${SERVICE[1]}
reader=${SERVICE[0]}
jq -c --arg name "$name" '
    .samples | to_entries[] |
    {id:(.key|tostring),model:$name,task:"generate",trace:true,
     input:{input_ids:.value.prompt,max_new_tokens:16,stream:true,
            return_logprobs:true,temperature:0,top_k:1}}
' "$ref" >"$d/requests"
# Wait for the terminal frame before submitting another prompt.
while IFS= read -r request; do
    printf '%s\n' "$request" >&"$writer"
    for ((i=0;i<16;i++)); do
        IFS= read -r -t 120 line <&"$reader"
        printf '%s\n' "$line"
    done
done <"$d/requests" >"$d/serial"
exec {writer}>&-
wait "$pid"
jq -es --slurpfile timed "$timed" '
    def median: sort | (.[3]+.[4])/2000000;
    if length!=480 then error("missing stream frames") else . end |
    map(select(.ok)) |
    if length!=30 then error("missing final responses") else . end |
    to_entries | map(.key as $i | .value as $reply | $timed[0].samples[$i] as $s |
        [$reply.trace[]|select(.phase=="decode")] as $events |
        [$events[].resources.generation_timing.steps[]] as $steps |
        if ($reply.trace|length)!=16 or $reply.trace[0].phase!="prefill" or
           ($events|length)!=15 or any($events[]; .batch_width!=1 or .tokens!=1 or
             (.resources.generation_timing | .width!=1 or (.steps|length)!=1)) or
           $reply.id!=($i|tostring) or $reply.ok.token_ids!=$s.local.ids or
           $reply.ok.token_logprobs!=$s.local.token_logprobs or
           any($steps[]; (.device_stream_ns|type)!="number" or .device_stream_ns<=0)
        then error("mismatched decode trace at case \($i)") else
          {case:$i,length:$s.length,
           turn_ns:($events|map(.ms*1e6)|add|round),
           span_ns:(($events[-1].finish_us-$reply.trace[0].finish_us)*1000),
           device_ns:($steps|map(.device_stream_ns)|add),
           forward_ns:($steps|map(.forward_ns)|add),
           service_ns:($s.local.arrival_ns[-1]-$s.local.arrival_ns[0])}
        end) |
    {samples:.,medians_ms:(.[6:] | group_by(.length) | map({
       length:.[0].length,span:(map(.span_ns)|median),turn:(map(.turn_ns)|median),
       stream:(map(.device_ns)|median),forward:(map(.forward_ns)|median),
       service:(map(.service_ns)|median)}))}
' "$d/serial"
