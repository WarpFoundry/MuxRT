#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in first5 base5 baseRepeat firstRepeat;do
    bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
        <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc "$arm.jsonl.gz") |
        cmp - "$arm.json"
    jq -ne --slurpfile a <(gzip -dc ../lookup-tiles/repeat.jsonl.gz) \
           --slurpfile b <(gzip -dc "$arm.jsonl.gz") '
        def output: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        ($b|length)==45 and all($b[];(.result.ids|length)==16 and
            (.result.token_logprobs|length)==16 and (.result.trace|length)==16) and
        ($a|output)==($b|output)'
done
jq -e --slurpfile r ../lookup-tiles/resume.json '
    .scored and .samples==$r[0].samples and all(.samples[];.full==.resumed)
' resume.json
jq -ne --slurpfile a <(gzip -dc first5.jsonl.gz) --slurpfile b <(gzip -dc traced.jsonl.gz) '
    def output: map([.prompt,.result.ids,.result.token_logprobs]);
    ($a[:9]|output)==($b|output)'
awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' kernels.tsv |
    cmp - <(jq -r '.[]|select(.prompt_tokens==512)|.device|"\(.kernel_sum_ns) \(.kernels)"' device.json)
test "$(jq -r .worker_sha256 resume.json)" = "$(awk '$2=="installed/package/worker"{print $1}' binaries.sha256)"
awk '{s+=$1} END{printf "%.0f\n",s}' gaps.tsv | cmp - <(jq -r '.[2].device.idle_ns' device.json)
jq -ne --slurpfile a <(gzip -dc first5.jsonl.gz) --slurpfile b <(gzip -dc basetraced.jsonl.gz) '
    def output: map([.prompt,.result.ids,.result.token_logprobs]);
    ($a[:9]|output)==($b|output)'
jq -e --slurpfile ref device.json '
    def work: map([.prompt_tokens,.device.kernels,.device.d2h.bytes]);
    work==($ref[0]|work)' base-device.json
awk '{s+=$1} END{printf "%.0f\n",s}' base-gaps.tsv | cmp - <(jq -r '.[2].device.idle_ns' base-device.json)
awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' base-kernels.tsv |
    cmp - <(jq -r '.[2].device|"\(.kernel_sum_ns) \(.kernels)"' base-device.json)
jq -es --slurpfile service <(gzip -dc first5.jsonl.gz) '
  .[0].id=="before" and .[-1].id=="after" and .[0].ok.token_ids==$service[0].result.ids and
  .[0].ok==.[-1].ok and .[0].plan==.[-1].plan and
  .[1].delta.index==0 and .[1].delta.token_id==$service[1].result.ids[0] and
  all(.[1:-1][];.id=="interrupt") and
  ([.[]|select(.cancel_requested==true)]|length)==1 and
  ([.[]|select(.error_kind=="cancelled")]|length)==1
' cancel.jsonl
cmp experts.json ../a4-experts.json
test "$(awk '$2=="base/package/worker"{print $1}' binaries.sha256)" = "$(jq -r .worker_sha256 resume.json)"
jq -e --slurpfile base ../placement-trials/broad-plan.json --slurpfile target final-inspect.json '
  . as $plan |
  .allocation as $a | $target[0] as $t |
  $plan.routing.fixed_order=="first-route" and ($plan|del(.routing.fixed_order))==$base[0] and
  $t.chunk==$a.chunk and $t.resident_mib["cpu:0"]==$a.host_mib and
  ($t.resident_mib["$device"]+$t.work_mib["$device"]+$t.session_mib["$device"])==$a.device_mib' first.json
for arm in base ''; do
    gzip -dc "${arm}copies.tsv.gz" |
        bash uploads.sh <(gzip -dc "${arm}traced.jsonl.gz") | cmp - "${arm}uploads.txt"
    awk '$2=="prefill"{s[$1]+=$3*$4;n[$1]+=$4}
         END{for(k in n)printf "%d %.0f %d\n",k,s[k],n[k]}' "${arm}uploads.txt" |
        sort -n | cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.h2d.bytes) \(.device.h2d.count)"' "${arm:+base-}device.json")
done
jq -e --slurpfile ref ../parallel-input/accuracy.json --arg digest "$(jq -r .worker_sha256 resume.json)" '
    .worker_sha256==$digest and del(.worker_sha256)==($ref[0]|del(.worker_sha256)) and
    (.panels|length)==2 and all(.panels[];.unchanged==384 and .control==.candidate)
' accuracy.json
