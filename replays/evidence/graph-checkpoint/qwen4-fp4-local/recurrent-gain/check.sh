#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash -n replay.sh
bash ../first-path/check.sh
gzip -t trial.patch.gz
bash score.sh stream.jsonl.gz |cmp - score.json
jq -e --slurpfile original ../mapped-promotion/retention.json '
    .retains_all==false and .development.mux_correct==241 and
    .development.lost_union==21 and .development.lost_union>$original[0].lost_union
' score.json >/dev/null
jq -es --slurpfile ref ../graph-match/reference.jsonl '
    length==7 and ($ref|length)==7 and
    (. as $out|[range(7) as $i|select($ref[$i].tokens[0]!=("token_id:"+($out[$i][0]|tostring)))|$i]==[2,3])' candidate.jsonl >/dev/null
jq -e --slurpfile ref ../first-path/report.json '
    $ref[0] as $r | .stages[:5]==$r.stages[:5] and .equal_prefix_rows==$r.equal_prefix_rows and
    .recurrent_on_equal_prefix.rows==420 and
    .recurrent_on_equal_prefix.relative_l2>$r.recurrent_on_equal_prefix.relative_l2 and
    .stages[-1].last.relative_l2<$r.stages[-1].last.relative_l2
' candidate.json >/dev/null
