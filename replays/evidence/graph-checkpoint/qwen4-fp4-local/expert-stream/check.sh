#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in base stream;do
    gzip -dc "$arm-trace.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) '
            def results: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
            length==9 and results==($base[:9]|results)' >/dev/null
    awk 'NF!=7 || $3<$4 || $4<0 || $5<$6 || $6<0 || (($4==0)!=($6==0)) {exit 1}
        END{if (NR!=6) exit 1}' "$arm-overlap.tsv"
    jq -r '.[] | [.prompt_tokens,.device.h2d.bytes,.device.h2d.sum_ns,.device.busy_ns,
        (.device.kernel_sum_ns+.device.h2d.sum_ns+.device.d2h.sum_ns)]|@tsv' "$arm-device.json" |
        awk 'NR==FNR {if ($2=="prefill") {bytes[$1]=$3*1769472;t[$1]=$5;covered[$1]=$6;sets[$1]=$7} next}
             !($1 in bytes) || bytes[$1]>$2 || t[$1]>$3 || covered[$1]!=($5+sets[$1]-$4) {exit 1}' "$arm-overlap.tsv" -
done
cmp <(cut -f1-3 base-overlap.tsv) <(cut -f1-3 stream-overlap.tsv)
cmp <(jq 'map([.prompt_tokens,.device.h2d.bytes,.device.kernels])' base-device.json) \
    <(jq 'map([.prompt_tokens,.device.h2d.bytes,.device.kernels])' stream-device.json)
cmp experts.json ../warp-fold/experts.json
for arm in base1 stream1 stream2 base2;do
    gzip -dc "$arm.jsonl.gz" |
        jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
          --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
        cmp - "$arm.json"
done
cmp logits.json ../warp-fold/logits.json
jq -e --slurpfile ref ../compact-greedy/resume.json \
    --arg worker "$(awk '$2=="stream/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
for split in questions holdout;do
    jq -e --slurpfile ref "../routed-batches/$split-tokens.json" '
      length==384 and .==($ref[0].rows|map([.[0],.[3]]))' "$split.json" >/dev/null
    jq --slurpfile ref "../routed-batches/$split-tokens.json" '
      [to_entries[]|select(.value[1]==$ref[0].rows[.key][1])]|length' "$split.json"
done
