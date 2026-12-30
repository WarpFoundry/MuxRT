#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp experts.json ../route-tails/experts.json
jq -e --slurpfile old ../routed-batches/a16.json --slurpfile target inspect.json '
  .allocation.pinned_expert_slots==606 and del(.allocation.pinned_expert_slots)==$old[0] and
  .allocation.host_mib==$target[0].resident_mib["cpu:0"] and
  .allocation.device_mib==($target[0]|.resident_mib["$device"]+.work_mib["$device"]+.session_mib["$device"])' plan.json >/dev/null
digest(){ awk -v file="$1/package/$2" '$2==file{print $1}' binaries.sha256; }
test -n "$(digest opt worker)"
test "$(digest off worker)" = "$(digest opt worker)"
test "$(digest base plugin.json)" = "$(digest off plugin.json)"
for arm in base pin off opt;do
    for run in {1..4};do
        gzip -dc "$arm$run.jsonl.gz" |
            jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
            --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
            cmp - "$arm$run.json"
    done
    gzip -dc "$arm"{1..4}.jsonl.gz | jq -es -f ../queued-reads/pooled.jq | cmp - "$arm-pooled.json"
done
for arm in base pin;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def output: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and output==($base[:9]|output)' >/dev/null
    awk '$2=="prefill"{idle[$1]+=$5} END{for(n in idle)printf "%d %.0f\n",n,idle[n]}' "$arm-gaps.tsv" |
        sort -n | cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.idle_ns)"' "$arm-device.json")
done
compare(){
    jq -n --slurpfile b3 <(gzip -dc "$1"1.jsonl.gz) --slurpfile q1 <(gzip -dc "$2"1.jsonl.gz) \
          --slurpfile b4 <(gzip -dc "$1"2.jsonl.gz) --slurpfile q2 <(gzip -dc "$2"2.jsonl.gz) \
          --slurpfile b5 <(gzip -dc "$1"3.jsonl.gz) --slurpfile q3 <(gzip -dc "$2"3.jsonl.gz) \
          --slurpfile b6 <(gzip -dc "$1"4.jsonl.gz) --slurpfile q4 <(gzip -dc "$2"4.jsonl.gz) \
          -f ../queued-reads/paired.jq | cmp - "$3"
}
compare base pin pilot.json
compare off opt paired.json
resume(){
    jq -e --slurpfile ref ../compact-greedy/resume.json --arg worker "$(digest "$1" worker)" '
        .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
        all(.samples[];.full==.resumed)' "$2" >/dev/null
}
resume pin pilot-resume.json
resume opt resume.json
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
