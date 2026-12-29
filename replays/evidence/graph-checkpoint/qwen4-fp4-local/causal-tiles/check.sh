#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
    <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc causal-five.jsonl.gz) |
    cmp - causal-five.json
cmp causal-stream.json ../device-routing/single-stream-a4.json
jq -ne --slurpfile old <(gzip -dc ../device-routing/single-five.jsonl.gz) \
       --slurpfile new <(gzip -dc causal-five.jsonl.gz) \
       --slurpfile traced <(gzip -dc traced.jsonl.gz) '
    def output: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
    ($new|length)==45 and all($new[]; (.result.ids|length)==16 and (.result.token_logprobs|length)==16)
    and ($new|output)==($old|output) and ($traced|output)==($new[:9]|output)'
awk '{s+=$1;n+=$2}END{printf "%.0f %.0f\n",s,n}' kernels.tsv |
    cmp - <(jq -r '.[]|select(.prompt_tokens==512)|.device|"\(.kernel_sum_ns) \(.kernels)"' device.json)
gzip -dc causal-five.jsonl.gz |jq -se '
    map(select(.warmup==false))|group_by(.prompt|length)|
    map([(.[0].prompt|length),(map(.result.device_prefill_ns/1e6)|sort|.[2])])'
jq -e --arg worker "$(awk '/causal-deploy/{print $1}' binaries.sha256)" \
    --slurpfile reference ../device-routing/accuracy.json '
    .worker_sha256==$worker and .panels==$reference[0].panels and
    (.diagnostics|length)==2' accuracy.json >/dev/null
jq -e '. as $data | all(range(2); . as $i |
    $data.diagnostics[$i] as $d | $data.panels[$i] as $p |
    $p.unchanged==384 and $d.diagnostic and $d.panel_sha256==$p.panel_sha256
    and $d.muxrt_sha256==$p.candidate.responses_sha256
    and $d.muxrt_correct==$p.candidate.overall.correct)' accuracy.json
