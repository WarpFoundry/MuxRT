#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 ]] || { echo "expected HOST DEPLOYMENT" >&2; exit 2; }
host=$1 dep=$2
evidence=$(realpath -e "$(dirname "$0")/../../replays/evidence/graph-checkpoint")
panel=$evidence/hyperflare-baseline/samples.json
expected=$evidence/qwen4-fp4-local/lengths.json
tmp=$(mktemp)
trap 'unlink "$tmp"' EXIT
name=$(jq -r .model "$dep/package/muxrt_model.json")
coproc SERVICE { MUXRT_MEASURE_WORKER_STEPS=1 MUXRT_LOCAL_STORAGE=reference "$host" run "$dep/deploy.json"; }
pid=$SERVICE_PID
writer=${SERVICE[1]}
reader=${SERVICE[0]}
while IFS= read -r request;do
    printf '%s\n' "$request" >&"$writer"
    for ((i=0;i<16;i++));do
        IFS= read -r -t 360 line <&"$reader"
        printf '%s\n' "$line" >>"$tmp"
        if [[ $line == *'"error":'* ]];then echo "$line" >&2; exit 1;fi
    done
done < <(jq -c --arg name "$name" '.samples[:3]|to_entries[]|
  {id:(.key|tostring),task:"generate",model:$name,trace:true,input:{input_ids:.value.prompt,max_new_tokens:16,stream:true,temperature:0,top_k:1}}' "$panel")
exec {writer}>&-
wait "$pid"
jq -es --slurpfile expected "$expected" --slurpfile panel "$panel" '
   . as $frames | [range(3) as $i | $frames[$i*16:($i+1)*16] as $part |
      ($part[-1].ok.token_ids) as $ids |
      if ($ids|length)!=16 or $ids!=$expected[0][$i] or
         ($panel[0].samples[$i].prompt|length)!=[16,128,512][$i] or
         any($part[]; .id!=($i|tostring)) or
         ([$part[:-1][].delta.token_id]!=$ids[:-1])
      then error("stream mismatch at input index \($i)") else $ids end]
' "$tmp"
