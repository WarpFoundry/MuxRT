#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
digest(){ awk -v path="$1/package/$2" '$2==path{print $1}' binaries.sha256; }
test -n "$(digest base worker)"
test -n "$(digest state worker)"
test "$(digest base worker)" != "$(digest state worker)"
test "$(digest base worker)" = "$(awk '$2=="opt/package/worker"{print $1}' ../dynamic-preload/binaries.sha256)"
test "$(digest base plugin.json)" = "$(digest state plugin.json)"
test "$(digest base plugin.json)" = "$(awk '$2=="opt/package/plugin.json"{print $1}' ../dynamic-preload/binaries.sha256)"
for arm in base state;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def output: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and output==($base[:9]|output)' >/dev/null
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5} END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' \
        "$arm-waves.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
    awk -v arm="$arm" '$2=="prefill"{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c) printf "%s %d %d %.3f\n",arm,n,c[n],t[n]/1e6}' "$arm-waves.tsv" | sort -k2n
    awk -v arm="$arm" '$3~/delta_span/{print arm,$1,$2,$4,$5/1e6}' "$arm-waves.tsv"
    for i in 1 2;do
        a="$arm$i"
        gzip -dc "$a.jsonl.gz" |
            jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
                --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
            cmp - "$a.json"
        gzip -dc "$a.jsonl.gz" | jq -es -f ../request-pressure/pressure.jq | cmp - "$a-pressure.json"
        gzip -dc "$a.jsonl.gz" | jq -es --rawfile csv <(gzip -dc "$a.csv.gz") -f ../request-pressure/clocks.jq | cmp - "$a-clocks.json"
    done
    echo "$arm"
    gzip -dc "$arm"{1,2}.jsonl.gz | jq -cs -f ../prefill-grid/median.jq
done
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="state/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
