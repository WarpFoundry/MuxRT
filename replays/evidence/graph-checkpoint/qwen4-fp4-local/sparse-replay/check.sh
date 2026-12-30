#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
gzip -dc rows.json.gz >"$tmp/data"
report(){
    jq -e --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile lengths ../matrix-routes/lengths.json -f report.jq "$1"
}
report "$tmp/data" | cmp - report.json
for edit in 'reverse' '.[0].pick=-1' '.[0].stats[14]-=1' '.[0].stats[0]=.[0].stats[14]+1' '.[0].stats[7]=-1';do
    jq "$edit" "$tmp/data" >"$tmp/bad"
    if report "$tmp/bad" >/dev/null 2>&1;then exit 1;fi
done
gzip -dc trace.jsonl.gz |jq -es --slurpfile base <(gzip -dc ../packed-scale/grouped-trace.jsonl.gz) '
    def output: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
    length==9 and output==($base|output)' >/dev/null
awk '$2=="prefill"{t[$1]+=$5;c[$1]+=$4}
    END{for(n in c)printf "%d %d %.0f\n",n,c[n],t[n]}' waves.tsv | sort -n |
    cmp - <(jq -r '.[]|[.prompt_tokens,.device.kernels,.device.kernel_sum_ns]|@tsv' device.json|tr '\t' ' '|sort -n)
awk '$2=="prefill" {
     t[$1]+=$5
     if($3~/project_wave|grouped_wave|tensor_wave|repair_gate|swiglu/)e[$1]+=$5
     if($3~/repair_gate/)r[$1]+=$5
} END{for(n in t)printf "%d %.3f %.3f %.3f\n",n,r[n]/1e6,e[n]/1e6,t[n]/1e6}' waves.tsv |sort -n
test "$(awk '{print $1}' full.sha256)" = "$(awk '$2=="a8.f32"{print $1}' ../vocabulary-rounding/rows.sha256)"
for arm in base1 base2 paired1 paired2;do
    gzip -dc "$arm.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq | cmp - "$arm-pressure.json"
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
            --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
gzip -dc {base,paired}{1,2}.jsonl.gz | jq -es -f ../packed-scale/service.jq | cmp - service.json
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="paired/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
done
