#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
predictions(){
    gzip -dc "$1" |tail -n +88 |jq -es -f ../joint-prefill/picks.jq
}
jq -en --slurpfile control <(predictions ../mapped-promotion/native.jsonl.gz) \
    --slurpfile trial <(predictions stream.jsonl.gz) \
    --slurpfile labels ../routed-batches/questions-tokens.json \
    --slurpfile first ../gb206-replay/first-questions.json \
    --slurpfile second ../gb206-replay/second-questions.json '
    $labels[0].rows as $rows |
    if ($rows|length)!=384 or ($control[0]|length)!=384 or ($trial[0]|length)!=384 or
       ($rows|map(first))!=($first[0]|map(first)) or ($rows|map(first))!=($second[0]|map(first))
    then error("invalid development coverage") else . end |
    [range(384) as $i | $rows[$i][1] as $expected |
        {id:$rows[$i][0],correct:$expected,control:$control[0][$i],trial:$trial[0][$i],
         first:$first[0][$i][1],second:$second[0][$i][1]}] |
    def reference: .first==.correct or .second==.correct;
    def gains: .control!=.correct and .trial==.correct;
    def losses: .control==.correct and .trial!=.correct;
    {changed:map(select(.trial!=.control))|length,
     gained:map(select(gains))|length,
     lost:map(select(losses))|length,
     recovered_reference:map(select(reference and gains)|.id),
     new_reference_losses:map(select(reference and losses)|.id),
     missed_by_both:map(select(reference and .control!=.correct and .trial!=.correct)|.id),
     changes:map(select(.trial!=.control))}'
