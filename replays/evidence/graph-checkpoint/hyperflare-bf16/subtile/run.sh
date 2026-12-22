#!/usr/bin/env bash
set -euo pipefail
host=${1:?host}
deployment=${2:?two-slot trial deployment}
questions=${3:?questions.json}
model=$(jq -er .model "$deployment/package/muxrt_model.json")
here=$(dirname "$(realpath -e "$0")")
prompts=$here/../../hyperflare-baseline/samples.json
jq -c --arg model "$model" '
  .samples[8].prompt as $p |
  (((9,15,16,17,31,32,33,47,64,65,112,127,128) as $n | (512,15,7,1) as $cap | [$n,$cap]),
  ((512,1,2,3,5,6,8,10,12,14) as $cap | [256,$cap]),
  ((129,143,255,256,257,384,511,512,513,523,528,543,577,640,1021) as $n | (512,15,9,4) as $cap | [$n,$cap]))
  | . as [$n,$cap] |
  {id:"\($n)-\($cap)",model:$model,task:"generate",input:{input_ids:($p+$p)[:$n],prefill_chunk:$cap,
   max_new_tokens:3,return_logprobs:true,temperature:0,top_k:1}}' "$prompts" |
   "$host" stream "$deployment/deploy.json" --reuse | cmp - <(gzip -dc "$here/checked.gz")
jq -c --arg model "$model" '
  .rows[]|(512,8) as $cap|{model:$model,id:"\(.id)-\($cap)",task:"generate",input:{input_ids:.tokens,
   prefill_chunk:$cap,max_new_tokens:1,temperature:0,top_k:1,return_logprobs:true}}' "$questions" |
   "$host" stream "$deployment/deploy.json" --reuse | cmp - <(gzip -dc "$here/allout.gz")
