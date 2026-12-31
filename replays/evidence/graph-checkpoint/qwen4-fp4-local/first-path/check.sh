#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash -n ../graph-match/capture.sh
gzip -t native.patch.gz
awk '$1!="residual" || $2!=NR-1 || $5<1 {exit 1} END{if(NR!=8)exit 1}' nodes.txt
awk 'NR==3{h=$1} END{exit !(NR==4 && h==$1)}' files.sha256
jq -e --slurpfile prev ../graph-match/report.json '
    [.stages[].name]==["embedding","normalized","mixed","qkvzba","convolved","recurrent","projected","residual"] and
    [.stages[].all.words/896]==[8192,8192,2048,12352,8192,4096,2048,8192] and
    all(.stages[]; .all.rows==896 and .last.rows==7 and .last.words*128==.all.words) and
    (.equal_prefix_rows|length==7 and add==420) and
    .convolved_on_equal_windows.rows==860 and .convolved_on_equal_windows.changed==0 and
    .recurrent_on_equal_prefix.changed_rows==420 and .recurrent_on_equal_prefix.rows==420 and .projected_on_equal_prefix.changed_rows==420 and
    .stages[0].all.changed==0 and .stages[1].all.changed==0 and
    (.stages[-1].last as $r | $prev[0].phases.prefill[0] |
       .words==$r.words and .changed==$r.changed and
       ((.relative_l2-$r.relative_l2)|fabs)<1e-12)
' report.json >/dev/null
bash -n blocks.sh
jq -e '
    keys==["128","16","32","8"] and
    all(.[]; (.positions|length)==128 and all(.positions[];.words==28672) and
        .all.words==3670016 and .first16.words==458752 and
        .all.changed==(.positions|map(.changed)|add) and
        .first16.changed==(.positions[:16]|map(.changed)|add) and
        .later.changed==.all.changed-.first16.changed and
        .positions[0].changed==0) and
    (to_entries|min_by(.value.all.relative_l2)|.key)=="16" and
    .["16"].first16.changed==199 and .["16"].positions[16].changed==6867
' blocks.json >/dev/null
