#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo '0bfd471cec30d6f1e6d22fe31a26ba799a23c2358bb964cea9aa2447aee07a15  plan.json' | sha256sum --strict --check -
jq -ne --slurpfile old ../tier-a4-plan.json --slurpfile new plan.json '
    ($old[0]|del(.allocation))==($new[0]|del(.allocation)) and
    ($new[0].allocation as $a | $a.chunk==$old[0].allocation.chunk and
    $a.fixed_per_layer*40+$a.host_expert_slots==10240 and
    $a.expert_slots-$a.fixed_per_layer*40>=320)'
for split in questions holdout; do
    jq -e --slurpfile probe "../flare-local/$split.json" '
      .unchanged==384 and .lost==0 and .gained==0 and .changed_incorrect==0 and
      .control==.candidate and .candidate.responses_sha256==$probe[0].muxrt_sha256 and
      .panel_sha256==$probe[0].panel_sha256 and .candidate.overall.correct==$probe[0].muxrt_correct
    ' "$split.json"
done
jq -ne --slurpfile old <(gzip -dc ../vector-projections/qread-five.jsonl.gz) \
    --slurpfile new <(gzip -dc compact-five.jsonl.gz) '
    def outputs: map([.round,.sample,.prompt,.result.ids,.result.token_logprobs]);
    ($old|length)==45 and ($old|outputs)==($new|outputs)'
bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
  <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc compact-five.jsonl.gz) |
  cmp - compact-five.json
