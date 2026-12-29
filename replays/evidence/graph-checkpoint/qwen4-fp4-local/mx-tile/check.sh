#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq -se --slurpfile prev ../full-dispatch/accuracy.json '
  def count: .both+.lost+.gained+.neither;
  def valid:
    .diagnostic and (.matched==false) and
    (.all|count)==384 and (.agreement|count)==384 and
    .control.panel_sha256==.candidate.panel_sha256 and
    .control.flare_probe_sha256==.candidate.flare_probe_sha256 and
    .control.raw_top1_correct==.candidate.raw_top1_correct and
    .control.muxrt_correct==.all.both+.all.lost and
    .candidate.muxrt_correct==.all.both+.all.gained and
    .control.muxrt_same_as_top1==.agreement.both+.agreement.lost and
    .candidate.muxrt_same_as_top1==.agreement.both+.agreement.gained and
    .control.top1_only_correct==.reference_correct.neither+.reference_correct.gained and
    .candidate.top1_only_correct==.reference_correct.neither+.reference_correct.lost and
    .control.raw_top1_correct==(.reference_correct|count) and
    (. as $r | all(["both","lost","gained","neither"][];
       $r.reference_correct[.]==$r.unique_reference_correct[.]+$r.tied_reference_correct[.]));
  map(.control)==$prev[0].diagnostics and all(.[];valid)
' development.json holdout.json
test "$(sha256sum <../placement-trials/broad-plan.json | cut -d' ' -f1)" = \
     "$(awk '$2=="validated.json"{print $1}' binaries.sha256)"
jq -e --arg worker "$(awk '$2=="mx/package/worker"{print $1}' binaries.sha256)" '
    .scored and .worker_sha256==$worker and
    (.samples|map(.length))==[16,128,512,513,1009] and
    all(.samples[];.full==.resumed and (.full.token_ids|length)==16 and
        (.full.token_logprobs|length)==16 and .first.position==.length and
        .second.position==(.length+7) and .first.token_ids==.full.token_ids[:1] and
        .second.token_ids==.full.token_ids[:8] and
        .first.token_logprobs==.full.token_logprobs[:1] and
        .second.token_logprobs==.full.token_logprobs[:8])
' mx-resume.json
bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
    <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc mx-5.jsonl.gz) |
    cmp - mx-5.json
jq -ne --slurpfile control <(gzip -dc ../full-dispatch/stable5.jsonl.gz) \
       --slurpfile trial <(gzip -dc mx-5.jsonl.gz) '
    def inputs:map([.round,.sample,.warmup,.prompt]);
    ($trial|length)==45 and ($control|inputs)==($trial|inputs) and
    all($trial[];(.result.ids|length)==16 and (.result.token_logprobs|length)==16 and
                 (.result.trace|length)==16)'
jq -ne --slurpfile trial <(gzip -dc mx-5.jsonl.gz) --slurpfile trace <(gzip -dc traced.jsonl.gz) \
    --slurpfile old <(gzip -dc ../full-dispatch/stable5.jsonl.gz) '
    def outputs:map([.prompt,.result.ids,.result.token_logprobs]);
    ($trial[:9]|outputs)==($trace|outputs) and
    ([range(45) as $i|select($old[$i].result.ids==$trial[$i].result.ids)]|length)==5'
awk '{s+=$1;n+=$2} END{printf "%.0f %.0f\n",s,n}' kernels.tsv |
    cmp - <(jq -r '.[]|select(.prompt_tokens==512)|.device|"\(.kernel_sum_ns) \(.kernels)"' device.json)
for arm in ../full-dispatch .;do
    awk '/EncodingE2|mx_activation|mx_group|mx_tile/{ns+=$1;n+=$2}
         END{printf "%.0f %.0f\n",ns,n}' "$arm/kernels.tsv"
done |cmp - <(printf '568878464 22150\n255347723 20230\n')
