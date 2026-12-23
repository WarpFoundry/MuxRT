#!/usr/bin/env bash
# Capture a separately provisioned vLLM peer, without linking it into MuxRT.
set -euo pipefail
model=$(realpath -e "$1")
panel=$(realpath -e "$2")
ref=$(realpath -e "$3")
out=$4
tool=$5
port=18879
test -z "$(ss -Hlnpt "sport = :$port")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
jq -c '.samples|=map({prompt:(.prompt|map(1024+(.%45000))),warmup})|{samples}' "$ref" > "$work/inputs"
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
shift 5
vllm serve "$model" --host 127.0.0.1 --port "$port" --served-model-name reference \
  --dtype bfloat16 --kv-cache-dtype auto --max-num-seqs 1 --max-model-len 1024 \
  --max-num-batched-tokens 1024 --disable-prefix-caching --disable-log-requests \
  --gpu-memory-utilization 0.85 --generation-config vllm --attention-backend FLASH_ATTN \
  --cudagraph-capture-sizes 1 "$@" >&2 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || :; wait "$pid" || :; find "$work" -depth -delete' EXIT
for i in {1..300};do
    kill -0 "$pid"
    if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1;then
        ss -Hlnpt "sport = :$port" | grep -F "pid=$pid," >&2
        "$tool" "$panel" "$work/inputs" >"$work/report"
        mv "$work/report" "$out"
        exit 0
    fi
    sleep 1
done
exit 1
