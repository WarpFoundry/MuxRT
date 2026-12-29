#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in input5 base5 baseRepeat inputRepeat;do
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
jq -ne --slurpfile a <(gzip -dc input5.jsonl.gz) --slurpfile b <(gzip -dc traced.jsonl.gz) '
    def output: map([.prompt,.result.ids,.result.token_logprobs]);
    ($a[:9]|output)==($b|output)'
awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' kernels.tsv |
    cmp - <(jq -r '.[]|select(.prompt_tokens==512)|.device|"\(.kernel_sum_ns) \(.kernels)"' device.json)
test "$(jq -r .worker_sha256 resume.json)" = "$(awk '$2=="installed/package/worker"{print $1}' binaries.sha256)"
awk '{s+=$1} END{printf "%.0f\n",s}' gaps.tsv | cmp - <(jq -r '.[2].device.idle_ns' device.json)
jq -ne --slurpfile a <(gzip -dc input5.jsonl.gz) --slurpfile b <(gzip -dc basetraced.jsonl.gz) '
    def output: map([.prompt,.result.ids,.result.token_logprobs]);
    ($a[:9]|output)==($b|output)'
jq -e --slurpfile ref device.json '
    def work: map([.prompt_tokens,.device.kernels,.device.h2d.bytes,.device.d2h.bytes]);
    work==($ref[0]|work)' base-device.json
awk '{s+=$1} END{printf "%.0f\n",s}' base-gaps.tsv | cmp - <(jq -r '.[2].device.idle_ns' base-device.json)
awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' base-kernels.tsv |
    cmp - <(jq -r '.[2].device|"\(.kernel_sum_ns) \(.kernels)"' base-device.json)
test "$(awk 'NR==1{print $1}' binaries.sha256)" = "$(awk '$2=="installed/package/worker"{print $1}' ../recurrent-span/binaries.sha256)"
cmp lookup.json ../batched-prefill/lookup.json
jq -es --slurpfile service <(gzip -dc input5.jsonl.gz) '
  .[0].id=="before" and .[-1].id=="after" and .[0].ok.token_ids==$service[0].result.ids and
  .[0].ok==.[-1].ok and .[0].plan==.[-1].plan and
  .[1].delta.index==0 and .[1].delta.token_id==$service[1].result.ids[0] and
  all(.[1:-1][];.id=="interrupt") and
  ([.[]|select(.cancel_requested==true)]|length)==1 and
  ([.[]|select(.error_kind=="cancelled")]|length)==1
' cancel.jsonl
for file in worker plugin.json; do
    test "$(awk -v file="$file" '$2=="final/mixed-moe/"file{print $1}' rebuild.sha256)" = \
         "$(awk -v file="$file" '$2=="rebuilt/mixed-moe/"file{print $1}' rebuild.sha256)"
done
test "$(awk '$2=="final/mixed-moe/worker"{print $1}' rebuild.sha256)" = "$(jq -r .worker_sha256 resume.json)"
test "$(awk '$2=="base/package/plugin.json"{print $1}' rebuild.sha256)" = \
     "$(awk '$2=="installed/package/plugin.json"{print $1}' rebuild.sha256)"
jq -e --slurpfile ref ../recurrent-span/accuracy.json --arg digest "$(jq -r .worker_sha256 resume.json)" '
    .worker_sha256==$digest and del(.worker_sha256)==($ref[0]|del(.worker_sha256)) and
    (.panels|length)==2 and all(.panels[];.unchanged==384 and .control==.candidate) and
    all(range(2);. as $i | $ref[0].panels[$i].candidate.responses_sha256==$ref[0].diagnostics[$i].muxrt_sha256)
' accuracy.json
for arm in base- ''; do
    report="recheck/${arm}device.json"
    jq -ne --slurpfile a <(gzip -dc input5.jsonl.gz) \
       --slurpfile b <(gzip -dc "recheck/${arm%-}traced.jsonl.gz") '
        def output: map([.prompt,.result.ids,.result.token_logprobs]);
        ($a[:9]|output)==($b|output)'
    jq -e --slurpfile ref device.json '
        def work: map([.prompt_tokens,.device.kernels,.device.h2d.bytes,.device.d2h.bytes]);
        work==($ref[0]|work)' "$report"
    awk '{s+=$1} END{printf "%.0f\n",s}' "recheck/${arm}gaps.tsv" | cmp - <(jq -r '.[2].device.idle_ns' "$report")
    awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' "recheck/${arm}kernels.tsv" |
        cmp - <(jq -r '.[2].device|"\(.kernel_sum_ns) \(.kernels)"' "$report")
done
