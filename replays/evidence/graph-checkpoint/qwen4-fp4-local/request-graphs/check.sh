#!/usr/bin/env bash
set -euo pipefail
[[ $# == 0 || $# == 2 ]] || { echo 'expected optional EVENTS REQUESTS' >&2;exit 2; }
if [[ $# == 2 ]];then
    events=$(realpath -e "$1")
    requests=$(realpath -e "$2")
fi
cd "$(dirname "$0")"
report(){
    jq -L . -es --slurpfile events "$1" --slurpfile catalog ../gb206-replay/graph-operands.json \
        --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile sizes ../matrix-routes/lengths.json --slurpfile native ../grouped-strides/answers.json \
        -f report.jq "$2"
}
if [[ $# == 2 ]];then
    report "$events" "$requests"
    exit
fi
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
gzip -dc events.jsonl.gz >"$tmp/events"
gzip -dc requests.jsonl.gz >"$tmp/requests"
report "$tmp/events" "$tmp/requests" |cmp - report.json
cmp verified.txt ../grouped-strides/verified.txt
jq -e '.model=="reference" and .root=="Qwen4-35B-A3B-FP4-Local" and
  .max_model_len==2048 and .profile.max_concurrency==1 and
  .profile.prefill_chunk_size==512 and .profile.vocab_size==248320 and
  (.clamps|length)==7 and all(.clamps[];.=="0")' profile.json >/dev/null
# Discarded launches, out-of-order rows and nonwinning choices must fail.
reject(){
    if report "$1" "$2" >/dev/null 2>&1;then echo 'accepted damaged run' >&2;exit 1;fi
}
reject <(sed '15d' "$tmp/events") "$tmp/requests"
reject "$tmp/events" <(jq -c 'if input_line_number==385 then .start-=1 else . end' "$tmp/requests")
reject "$tmp/events" <(jq -c 'if input_line_number==10 then .pick=248319 else . end' "$tmp/requests")
reject "$tmp/events" <(sed '1d' "$tmp/requests")
