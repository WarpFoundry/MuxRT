#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp experts.json ../expert-stream/experts.json
for arm in base pair full dispatch;do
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
        if ($3~/joint_tile.*EncodingE2ELb1E|channel_tile.*EncodingE2/) mx[k]+=$5
        if ($3~/joint_tile.*EncodingE0|channel_tile.*EncodingE0/) bf[k]+=$5
    } END{for(k in mx) printf "%s %s %.3f %.3f\n",arm,k,mx[k]/1e6,bf[k]/1e6}' "$arm-waves.tsv" | sort -k2,2n -k3
done
for arm in base1 pair1 full1 dispatch1 base2 dispatch2 dispatch3 base3 dispatch4 base4;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
# The shared filter names the controls b3..b6. Bind them in pairing order.
jq -n --slurpfile b3 <(gzip -dc base1.jsonl.gz) --slurpfile q1 <(gzip -dc dispatch1.jsonl.gz) \
      --slurpfile b4 <(gzip -dc base2.jsonl.gz) --slurpfile q2 <(gzip -dc dispatch2.jsonl.gz) \
      --slurpfile b5 <(gzip -dc base3.jsonl.gz) --slurpfile q3 <(gzip -dc dispatch3.jsonl.gz) \
      --slurpfile b6 <(gzip -dc base4.jsonl.gz) --slurpfile q4 <(gzip -dc dispatch4.jsonl.gz) \
      -f ../queued-reads/paired.jq | cmp - paired.json
for arm in base dispatch;do
    gzip -dc "$arm"{1..4}.jsonl.gz | jq -es -f ../queued-reads/pooled.jq | cmp - "$arm-pooled.json"
done
cmp logits.json ../route-widths/logits.json
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="dispatch/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
