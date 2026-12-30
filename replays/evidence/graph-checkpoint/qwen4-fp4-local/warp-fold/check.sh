#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in base fold;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def results: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and results==($base[:9]|results)' >/dev/null
    awk '{c[$1]+=$2;t[$1]+=$3} END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' \
        "$arm-kernels.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
    awk -v arm="$arm" '{
        total[$1]+=$3
        if ($4~/joint_tile.*ELb1E|channel_tile/) {
            if ($4~/EncodingE2/) mx[$1]+=$3
            else if ($4~/EncodingE0/) bf[$1]+=$3
            else exit 1
        }
    } END{for(n in total) printf "%s %d %.2f %.2f %.2f\n",arm,n,bf[n]/1e6,mx[n]/1e6,total[n]/1e6}' \
        "$arm-kernels.tsv" | sort -nk2
done
cmp <(cut -f1,2,4 base-kernels.tsv | sort) <(cut -f1,2,4 fold-kernels.tsv | sort)
for arm in fold1 base1 base2 fold2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
cmp logits.json ../queued-reads/logits.json
cmp experts.json ../queued-reads/experts.json
for arm in base fold;do
    jq -er '.[]|[.prompt_tokens,.device.idle_ns]|@tsv' "$arm-device.json" |
        cmp - <(awk '$2=="prefill"{time[$1]+=$5} END{for(n in time) printf "%d\t%.0f\n",n,time[n]}' "$arm-gaps.tsv"|sort -n)
done
cmp <(awk '$3=="before_expert_upload"{print $1,$2,$4}' base-gaps.tsv) \
    <(awk '$3=="before_expert_upload"{print $1,$2,$4}' fold-gaps.tsv)
cmp <(jq 'map([.prompt_tokens,.device.h2d.bytes])' base-device.json) \
    <(jq 'map([.prompt_tokens,.device.h2d.bytes])' fold-device.json)
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="fold/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
