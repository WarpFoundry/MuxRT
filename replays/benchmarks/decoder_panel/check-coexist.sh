#!/usr/bin/env bash
# Submit independent scored baselines together. Cancel an extra live request
# on the first model while all peers and a replacement request are queued.
set -euo pipefail
[[ $# -ge 4 ]] || { echo 'expected HOST DEPLOY.json SCORED.json PEER.json [...]' >&2;exit 2; }
host=$(realpath -e "$1")
catalog=$(realpath -e "$2")
shift 2
here=$(dirname "$(realpath "$0")")
work=$(mktemp -d)
cleanup() {
    if [[ -n ${pid:-} ]]; then
        if [[ -n ${writer:-} ]];then exec {writer}>&-;fi
        wait "$pid" || true
    fi
    find "$work" -depth -delete
}
trap cleanup EXIT
jq -es '
    if length<2 or (map(.model)|unique|length)!=length or
        any(.[]; .scored!=true or (.samples|map(.length))!=[16,128,512,513,1009])
    then error("expected distinct scored five-length baselines") else . end
' "$@" >"$work/baselines"
jq -cr '
    def request($name;$id;$len):
        {model:$name,id:$id,task:"generate",trace:true,
         input:{input_ids:[range($len)|(.%97)+16],max_new_tokens:16,
                return_logprobs:true,temperature:0,top_k:1}};
    request(.[0].model;"interrupt";128) | .input.stream=true | .input.max_new_tokens=256
' "$work/baselines" >"$work/order"
coproc SERVICE { exec "$host" run "$catalog"; }
pid=$SERVICE_PID writer=${SERVICE[1]} reader=${SERVICE[0]}
receive() {
    IFS= read -r -t 360 reply <&"$reader" || { echo 'service timeout or closed stream' >&2;return 1; }
    printf '%s\n' "$reply" |tee -a "$work/events"
}
batch() {
    jq -c --argjson i "$1" '
        (if $i%2==1 then reverse else . end)[] |
        {model:.model,id:("\($i)/"+.model),task:"generate",trace:true,
         input:{input_ids:[range(.samples[$i].length)|(.%97)+16],max_new_tokens:16,
                return_logprobs:true,temperature:0,top_k:1}}
    ' "$work/baselines"
}
packet=$(batch 1)
packet+=$'\n{"cancel":"interrupt"}'
for i in 0 1 2 3 4; do
    if (( i==1 ));then
        head -1 "$work/order" >&"$writer"
        IFS= read -r -t 360 first <&"$reader"
        printf '%s\n' "$packet" >&"$writer"
        printf '%s\n' "$first" |tee -a "$work/events"
        jq -e '.id=="interrupt" and .delta.index==0' <<<"$first" >/dev/null
        ack=0 cancelled=0
    else
        batch "$i" >&"$writer"
        ack=1 cancelled=1
    fi
    finished=0
    while ((finished < $# || !ack || !cancelled));do
        receive
        kind=$(jq -er 'if .id!="interrupt" then "done" elif .cancel_requested then "ack"
            elif .error_kind=="cancelled" then "cancelled" elif .delta!=null then "delta"
            else error("unexpected interruption reply") end' <<<"$reply")
        case $kind in
            done) finished=$((finished+1)) ;;
            ack) [[ $ack == 0 ]];ack=1 ;;
            cancelled) [[ $cancelled == 0 ]];cancelled=1 ;;
            delta) [[ $cancelled == 0 ]] ;;
        esac
    done
done
exec {writer}>&-
unset writer
wait "$pid"
unset pid
jq -es --slurpfile baseline "$work/baselines" -f "$here/coexist.jq" "$work/events" >&2
