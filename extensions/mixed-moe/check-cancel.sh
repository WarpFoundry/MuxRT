#!/usr/bin/env bash
# Exercise the installed service with a dirty recurrent state and a live KV cache.
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected HOST DEPLOYMENT' >&2; exit 2; }
host=$1 dep=$2
evidence=$(realpath -e "$(dirname "$0")/../../replays/evidence/graph-checkpoint")
panel=$evidence/hyperflare-baseline/samples.json
expected=$evidence/qwen4-fp4-local/lengths.json
name=$(jq -er .model "$dep/package/muxrt_model.json")
coproc SERVICE { MUXRT_LOCAL_STORAGE=reference "$host" run "$dep/deploy.json"; }
pid=$SERVICE_PID writer=${SERVICE[1]} reader=${SERVICE[0]}
receive() {
    IFS= read -r -t 360 reply <&"$reader"
    printf '%s\n' "$reply"
}
submit() {
    jq -c --arg model "$name" --arg id "$1" --argjson sample "$2" --argjson limit "$3" '
      {id:$id,task:"generate",model:$model,input:{input_ids:.samples[$sample].prompt,
       max_new_tokens:$limit,stream:($id=="interrupt"),temperature:0,top_k:1}}' "$panel" >&"$writer"
}
probe() {
    submit "$1" 0 16
    receive
    jq -e --arg id "$1" --slurpfile expected "$expected" '
        .id==$id and .error==null and .ok.token_ids==$expected[0][0]' <<<"$reply" >/dev/null
}
probe before
submit interrupt 1 256
receive
jq -e --slurpfile expected "$expected" '
  .id=="interrupt" and .delta.index==0 and .delta.token_id==$expected[0][1][0]' <<<"$reply" >/dev/null
printf '%s\n' '{"cancel":"interrupt"}' >&"$writer"
ack=0 cancelled=0 next=1
while (( !ack || !cancelled )); do
    receive
    event=$(jq -er --argjson next "$next" '
      if .id!="interrupt" then error("wrong request")
      elif .cancel_requested==true then "ack"
      elif .error_kind=="cancelled" then "cancelled"
      elif .delta.index==$next and .delta.token_id!=null then "delta"
      else error("unexpected cancellation result") end' <<<"$reply")
    case "$event" in
        ack) [[ $ack == 0 ]]; ack=1 ;;
        cancelled) [[ $cancelled == 0 ]]; cancelled=1 ;;
        delta) (( !cancelled && next < 255 )); next=$((next+1)) ;;
    esac
done
probe after
exec {writer}>&-
wait "$pid"
