#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash report.sh | cmp - report.json
jq -e --slurpfile ref ../reference-repeat/report.json '
  . as $runs |
  all(range(2); . as $i | $ref[0][$i+1] as $r | $runs[$i] |
    .split==$r.split and .base_correct==$r.correct.a16 and
    .first.base_misses==$r.first_vs_a16.left_only and
    .second.base_misses==$r.second_vs_a16.left_only and
    .both.base_misses==$r.repeated_losses_a16 and
    .base_correct-(.lost|length)+(.gained|length)==.trial_correct and
    (.lost+.gained+.changed_wrong|unique|length)==.changed_ids and
    (.first.trial_misses+.second.trial_misses|unique)==(.either.trial_misses|sort) and
    .first.questions+.second.questions==.both.questions+.either.questions and
    all(.first,.second,.both,.either;
        (.base_misses-.trial_misses)==.recovered and
        (.trial_misses-.base_misses)==.new_losses))' report.json >/dev/null
bash report.sh ../tile-policy | jq -e 'all(.[];.changed_ids==0 and .base_correct==.trial_correct)' >/dev/null
tmp=$(mktemp -d)
trap 'rm -f "$tmp/questions.json" "$tmp/holdout.json"; rmdir "$tmp"' EXIT
cp ../tile-policy/holdout.json "$tmp/"
for filter in '.[1:]' 'reverse' '.[1]=.[0]' '.[1][1]=248320' '.[1][1]=0.5' '.[1]+=[0]' '.,.';do
    jq "$filter" ../tile-policy/questions.json >"$tmp/questions.json"
    if bash report.sh "$tmp" >/dev/null 2>&1;then echo "accepted malformed trial $filter" >&2;exit 1;fi
done
