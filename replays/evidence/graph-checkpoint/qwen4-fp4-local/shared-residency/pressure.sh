#!/usr/bin/env bash
set -euo pipefail
coproc RUN { exec "$1" run "$2"; }
pid=$RUN_PID writer=${RUN[1]} reader=${RUN[0]}
for i in 1 2 0 1 2;do
 jq -c --argjson i "$i" '{model:.[$i].model,id:("probe/"+.[$i].model),task:"generate",trace:true,input:{input_ids:[range(16)|.+16],max_new_tokens:16,return_logprobs:true,temperature:0,top_k:1}}' "$3" >&"$writer"
 IFS= read -r -t 180 reply <&"$reader"
 printf '%s\n' "$reply"
done
exec {writer}>&-
wait "$pid"
