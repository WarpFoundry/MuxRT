#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp experts.json ../exact-products/experts.json
digest(){ awk -v path="$1/package/$2" '$2==path{print $1}' binaries.sha256; }
test "$(digest base worker)" = "$(awk '$2=="state/package/worker"{print $1}' ../recurrent-columns/binaries.sha256)"
test "$(digest base plugin.json)" = "$(awk '$2=="state/package/plugin.json"{print $1}' ../recurrent-columns/binaries.sha256)"
for arm in base pair packet;do
    test "$(digest "$arm" plugin.json)" = "$(digest base plugin.json)"
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def output: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and output==($base[:9]|output)' >/dev/null
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5} END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' \
        "$arm-waves.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
    awk -v arm="$arm" '$2=="prefill"{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c) printf "%s %d %d %.3f\n",arm,n,c[n],t[n]/1e6}' "$arm-waves.tsv" | sort -k2n
    awk -v a="$arm" '$2=="prefill" && $3~/project_wave|grouped_wave|swiglu/ {t[$1]+=$5}
        END {for(n in t) printf "%s %d %.3f\n",a,n,t[n]/1e6}' "$arm-waves.tsv" | sort -k2n
done
for arm in base pair;do
    for i in {1..4};do
        a="$arm$i"
        gzip -dc "$a.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq | cmp - "$a-pressure.json"
        gzip -dc "$a.jsonl.gz" | jq -es --rawfile csv <(gzip -dc "$a.csv.gz") -f ../request-pressure/clocks.jq | cmp - "$a-clocks.json"
    done
    for run in {1..4}; do
        gzip -dc "$arm$run.jsonl.gz" |
            jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
                --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
            cmp - "$arm$run.json"
    done
    gzip -dc "$arm"{1..4}.jsonl.gz | jq -s -f ../queued-reads/pooled.jq | cmp - "$arm-pooled.json"
done
compare(){
    jq -n --slurpfile b3 <(gzip -dc "$1"1.jsonl.gz) --slurpfile q1 <(gzip -dc "$2"1.jsonl.gz) \
          --slurpfile b4 <(gzip -dc "$1"2.jsonl.gz) --slurpfile q2 <(gzip -dc "$2"2.jsonl.gz) \
          --slurpfile b5 <(gzip -dc "$1"3.jsonl.gz) --slurpfile q3 <(gzip -dc "$2"3.jsonl.gz) \
          --slurpfile b6 <(gzip -dc "$1"4.jsonl.gz) --slurpfile q4 <(gzip -dc "$2"4.jsonl.gz) \
          -f ../queued-reads/paired.jq | cmp - "$3"
}
compare base pair paired.json
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="pair/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
jq -e '.rows==58 and .width==248320 and .compared==(.rows*.width)
    and (.input_sha256|test("^[a-f0-9]{64}$")) and (.fp32_sha256|test("^[a-f0-9]{64}$"))' logits.json >/dev/null
