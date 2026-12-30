#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp experts.json ../expert-stream/experts.json
for arm in base exact parallel;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def results: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and results==($base[:9]|results)' >/dev/null
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5} END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' \
        "$arm-waves.tsv" | sort -n |
        cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' "$arm-device.json")
    cmp <(cut -f1-4 base-waves.tsv) <(cut -f1-4 "$arm-waves.tsv")
    awk -v arm="$arm" '{
        k=$1" "$2
        if ($3~/grouped_wave|project_wave/) wave[k]+=$5
        if ($3~/9attentionI/) attn[k]+=$5
    } END{for(k in wave) printf "%s %s %.3f %.3f\n",arm,k,wave[k]/1e6,attn[k]/1e6}' "$arm-waves.tsv" | sort -k2,2n -k3
done
for arm in base1 exact1 exact2 base2 parallel1 exact3 exact4 parallel2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
cmp logits.json ../expert-stream/logits.json
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="parallel/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
