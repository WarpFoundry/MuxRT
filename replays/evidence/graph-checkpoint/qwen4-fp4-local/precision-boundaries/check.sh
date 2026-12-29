#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(awk '/span-deploy/{print $1}' binaries.sha256)" = \
    "$(jq -er .worker_sha256 ../projection-groups/accuracy.json)"
jq -se --slurpfile prev ../projection-groups/accuracy.json '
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
