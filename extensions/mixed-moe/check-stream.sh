#!/usr/bin/env bash
# The direct integration probe takes raw token IDs, independent of chat formatting.
set -euo pipefail
opts=()
while [[ ${1:-} == --kv-e4m3 || ${1:-} == --moe-a4 ]]; do opts+=("$1"); shift; done
[[ $# == 1 || $# == 2 ]] || { echo 'expected [--kv-e4m3] [--moe-a4] CHECKPOINT [LAYOUT]' >&2; exit 2; }
root=$(realpath -e "$1")
plan=-
if [[ $# == 2 ]]; then plan=$(realpath -e "$2"); fi
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
    -arch="${MUXRT_CUDA_ARCH:-sm_120a}" -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
    extensions/mixed-moe/stream.cu -o "$tmp/stream"
cat >"$tmp/requests" <<'INPUT'
{"input_ids":[760,6511,314,9338,369],"max_new_tokens":4,"verify_recompute":true}
{"input_ids":[760,6511,314,9564,369],"max_new_tokens":3,"verify_recompute":true}
{"input_ids":[248320],"max_new_tokens":1}
{"input_ids":[760,6511,314,6124,369],"max_new_tokens":3,"verify_recompute":true}
{"input_ids":[760,6511,314,9338,369],"max_new_tokens":4,"step":1}
{"input_ids":[760,6511,314,9338,369],"max_new_tokens":4,"step":3}
{"input_ids":[760,6511,314,9338,369,11751,13,561,6511,314,9564,369],"max_new_tokens":2,"step":3,"verify_recompute":true}
{"input_ids":[760],"max_new_tokens":1,"step":33}
{"input_ids":[760],"max_new_tokens":1,"step":1.5}
{"input_ids":[760],"max_new_tokens":1,"step":0}
{"input_ids":[760,6511,314,9338,369,11751,13,561,6511,314,9564,369,25358,13,561,760],"max_new_tokens":4,"step":8,"verify_recompute":true}
INPUT
"$tmp/stream" "$root" "$plan" 2048 "${opts[@]}" <"$tmp/requests" >"$tmp/out"
jq -nce --slurpfile req "$tmp/requests" --slurpfile res "$tmp/out" '
  if ($res|length)!=($req|length) or $res[2].error!="invalid input ID"
     or any($res[7:10][]; .error!="invalid chunk")
     or $res[10].verified_positions!=4 or $res[10].verified_width!=248320
     or any(range(0;7)|select(.!=2); . as $i |
       ($res[$i].token_ids|length)!=$req[$i].max_new_tokens or
       ($req[$i].verify_recompute and ($res[$i].verified_positions!=$req[$i].max_new_tokens or $res[$i].verified_width!=248320)))
     or ([$res[0,1,3,6].token_ids[0]]!=[11751,19241,25358,19241])
     or any($res[4,5];.token_ids!=$res[0].token_ids or .logits!=$res[0].logits)
  then error("decoder replay mismatch: "+($res|tostring)) else
    [range(0;7) as $i|{input:$req[$i],result:($res[$i]|del(.ms,.elapsed_ms))}] end'
