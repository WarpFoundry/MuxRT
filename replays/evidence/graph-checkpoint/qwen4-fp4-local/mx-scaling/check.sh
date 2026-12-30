#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in scaled1 base1 base2 scaled2 full1 base3 base4 full2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
for arm in base scaled full;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc base1.jsonl.gz) '
          def results: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
          length==9 and results==($base[:9]|results)' >/dev/null
    awk '{count[$1]+=$2;sum[$1]+=$3} END{for(n in count) printf "%d %d %.0f\n",n,count[n],sum[n]}' \
        "$arm-kernels.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
    awk -v arm="$arm" '$4~/EncodingE2|mx_activation/ {
         all[$1]+=$3
         if ($4~/channel_tile|joint_tile.*ELb1E/) wide[$1]+=$3
    } END{for(n in all) printf "%s %d %.3f %.3f\n",arm,n,all[n]/1e6,wide[n]/1e6}' \
        "$arm-kernels.tsv" | sort -nk2
done
cmp full-logits.json scaled-logits.json
jq -e '.rows==58 and .width==248320 and .compared==.rows*.width and
    all(.fp32_sha256,.input_sha256;test("^[a-f0-9]{64}$"))' full-logits.json >/dev/null
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="full/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
