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
