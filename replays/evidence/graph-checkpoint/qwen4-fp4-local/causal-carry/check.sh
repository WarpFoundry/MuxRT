#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash -n ../recurrent-gain/replay.sh
bash -n splits.sh
gzip -t trial.patch.gz
sed -n '3,6p' run.sha256 |cmp - <(tail -4 ../mapped-promotion/native.sha256)
bash ../recurrent-gain/score.sh stream.jsonl.gz |cmp - score.json
bash changes.sh |cmp - changes.json
jq -e --slurpfile control ../mapped-promotion/retention.json --slurpfile result score.json '
    $result[0].development as $d | $control[0] as $c |
    (.changes|length)==.changed and .gained-.lost==($d.mux_correct-$c.mux_correct) and
    (.recovered_reference|length)+(.missed_by_both|length)==$c.lost_union and
    (.new_reference_losses|length)+(.missed_by_both|length)==$d.lost_union and
    $result[0].retains_all==($d.lost_union==0)' changes.json >/dev/null
jq -e '.sealed and .used_bytes<=.high_water_bytes and .high_water_bytes<=.pool_limit_bytes' pool.json >/dev/null
awk '$1=="schedules" && $2==65 {s++}
     $1=="output_words" && $2==65*4096 {o++}
     $1=="state_words" && $2==32*128*128 {m++}
     $1=="additional_bytes_per_session" && $2==12840960 {b++}
     END{exit !(s==1 && o==1 && m==1 && b==1)}' splits.txt
