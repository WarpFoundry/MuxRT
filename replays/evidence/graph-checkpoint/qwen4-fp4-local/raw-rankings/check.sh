#!/usr/bin/env bash
# Check public aggregate invariants. Recompute individual ranks privately with check-top-five.sh.
set -euo pipefail
cd "$(dirname "$0")"
for name in questions holdout;do
    split=development
    if [[ $name == holdout ]]; then split=holdout; fi
    jq -e --slurpfile old ../first-route/accuracy.json --slurpfile alt "$name-control.json" \
          --slurpfile transitions "../$split-transitions.json" --arg split "$split" '
      def hist($n): length==6 and all(.[];type=="number" and .>=0 and floor==.) and add==$n;
      .summary as $s | $alt[0] as $t | $transitions[0] as $p |
      $s.split==$split and $s.total==384 and $s.diagnostic and
      [$old[0].diagnostics[]|select(.split==$split)]==[$s] and
      (.ranked_sha256|test("^[0-9a-f]{64}$")) and
      .all.count==384 and .losses.count==$s.top1_only_correct and .gains.count==$s.muxrt_only_correct and
      .all.same_winner==$s.muxrt_same_as_top1 and .all.flare_ties==$s.top_score_ties and
      all(.all,.losses,.gains; .count as $n |
        (.shared_tokens|hist($n)) and (.flare_winner_in_muxrt|hist($n)) and (.muxrt_winner_in_flare|hist($n))
        and .same_winner==.flare_winner_in_muxrt[0] and .same_winner==.muxrt_winner_in_flare[0]) and
      $t.diagnostic and $t.matched==false and $t.candidate==$s and
      $t.control.muxrt_sha256==$p.control.responses_sha256 and $s.muxrt_sha256==$p.candidate.responses_sha256 and
      $t.control.flare_probe_sha256==$s.flare_probe_sha256 and
      $t.reference_correct.neither+$t.reference_correct.lost==.losses.count and
      $t.reference_correct.neither+$t.reference_correct.gained==$t.control.top1_only_correct
    ' "$name-summary.json"
done
for arm in scores5;do
    bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
        <(gzip -dc ../flare-local/flare.jsonl.gz) <(gzip -dc "$arm.jsonl.gz") |
        cmp - "$arm.json"
    jq -ne --slurpfile a <(gzip -dc ../lookup-tiles/repeat.jsonl.gz) \
           --slurpfile b <(gzip -dc "$arm.jsonl.gz") '
        def output: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        ($b|length)==45 and all($b[];(.result.ids|length)==16 and
            (.result.token_logprobs|length)==16 and (.result.trace|length)==16) and
        ($a|output)==($b|output)'
done
jq -e --slurpfile r ../lookup-tiles/resume.json '
    .scored and .samples==$r[0].samples and all(.samples[];.full==.resumed)
' resume.json
test "$(jq -r .worker_sha256 resume.json)" = "$(awk '$2=="installed/package/worker"{print $1}' binaries.sha256)"
