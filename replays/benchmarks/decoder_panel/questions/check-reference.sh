#!/usr/bin/env bash
# A sampled response may coincidentally match argmax. Check the service first.
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected PORT MODEL' >&2;exit 2; }
port=$1 model=$2
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 && -n $model ]]
get() { curl -q --noproxy '*' --max-time 10 --fail -sS "http://127.0.0.1:$port/$1"; }
get v1/models | jq -e --arg model "$model" '
    [.data[] | select(.id==$model)] |
    if length!=1 then error("expected one matching model") else .[0] end |
    .flare as $f |
    def permits($key;$v):
        $f.sampling_ranges[$key] as $r |
        if $r==null then $f.sampling_defaults[$key]==$v else
          ($r.min|type)=="number" and ($r.max|type)=="number" and $r.min<=$v and $v<=$r.max end;
    if .root!="nvidia/Qwen4-35B-A3B-FP4-Local" or $f.vocab_size!=248320 or $f.max_concurrency!=1
    then error("wrong model or service geometry")
    elif (permits("top_k";1) and permits("temperature";0) and permits("top_p";1))|not
    then error("server cannot honor the requested greedy settings")
    else true end' >/dev/null
get metrics | awk '$1=="flare_speculative_draft_tokens" { n++; if ($2!="0") bad=1 }
    END{ if(n!=1 || bad){ print "missing or nonzero draft limit" > "/dev/stderr";exit 1 } }'
