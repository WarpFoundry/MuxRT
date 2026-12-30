#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in pipe1 base1 base2 pipe2 base3 queued1 queued2 base4 queued3 base5 base6 queued4;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
for arm in base queued;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc base1.jsonl.gz) '
          def results: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
          length==9 and results==($base[:9]|results)' >/dev/null
    jq -er '.[]|[.prompt_tokens,.device.idle_ns]|@tsv' "$arm-device.json" |
        cmp - <(awk '$2=="prefill"{time[$1]+=$5} END{for(n in time) printf "%d\t%.0f\n",n,time[n]}' "$arm-gaps.tsv"|sort -n)
done
cmp <(awk '$3=="before_expert_upload"{print $1,$2,$4}' base-gaps.tsv) \
    <(awk '$3=="before_expert_upload"{print $1,$2,$4}' queued-gaps.tsv)
cmp <(jq 'map([.prompt_tokens,.device.h2d.bytes])' base-device.json) \
    <(jq 'map([.prompt_tokens,.device.h2d.bytes])' queued-device.json)
jq -n --slurpfile b3 <(gzip -dc base3.jsonl.gz) --slurpfile q1 <(gzip -dc queued1.jsonl.gz) \
      --slurpfile b4 <(gzip -dc base4.jsonl.gz) --slurpfile q2 <(gzip -dc queued2.jsonl.gz) \
      --slurpfile b5 <(gzip -dc base5.jsonl.gz) --slurpfile q3 <(gzip -dc queued3.jsonl.gz) \
      --slurpfile b6 <(gzip -dc base6.jsonl.gz) --slurpfile q4 <(gzip -dc queued4.jsonl.gz) \
      -f paired.jq | cmp - paired.json
cmp logits.json ../mx-scaling/full-logits.json
for arm in base queued;do
    awk '{c[$1]+=$2;t[$1]+=$3} END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' \
        "$arm-kernels.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
    awk -v arm="$arm" '{
        total[$1]+=$3
        if ($4~/grouped_wave/) experts[$1]+=$3
        else if ($4~/joint_tile|channel_tile/) projections[$1]+=$3
    } END{for(n in total) printf "%s %d %.2f %.2f %.2f\n",arm,n,experts[n]/1e6,projections[n]/1e6,(total[n]-experts[n]-projections[n])/1e6}' \
        "$arm-kernels.tsv" | sort -nk2
done
gzip -dc base{3..6}.jsonl.gz | jq -es -f pooled.jq | cmp - base-pooled.json
gzip -dc queued{1..4}.jsonl.gz | jq -es -f pooled.jq | cmp - queued-pooled.json
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="queued/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
