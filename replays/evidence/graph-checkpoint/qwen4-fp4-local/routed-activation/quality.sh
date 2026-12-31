#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
picks(){ gzip -dc "$1"|jq -es -f ../joint-prefill/picks.jq; }
{
    jq '.[0:384]|map(last)' ../grouped-strides/answers.json
    picks ../joint-tiles/grid.jsonl.gz
    picks ../router-order/matrix.jsonl.gz
    picks ../joint-tiles/product.jsonl.gz
    picks candidate.jsonl.gz
} |jq -es --slurpfile a ../gb206-replay/first-questions.json \
    --slurpfile b ../gb206-replay/second-questions.json \
    --slurpfile labels ../routed-batches/questions-tokens.json '
    if length!=5 or any(.[];length!=384) then error("incomplete panel") else . end |
    . as $runs |
    [range(5) as $i |
      [range(384) as $q | $labels[0].rows[$q][1] as $y |
        {ok:($runs[$i][$q]==$y), a:($a[0][$q][1]==$y), b:($b[0][$q][1]==$y),
         prior:($runs[[0,0,1,2,3][$i]][$q]==$y)}] |
      {path:["native","grid","router_order","product","rounded"][$i],
       correct:map(select(.ok))|length,
       lost_vs_parent:map(select(.prior and (.ok|not)))|length,
       gained_vs_parent:map(select(.ok and (.prior|not)))|length,
       missed_first:map(select(.a and (.ok|not)))|length,
       missed_second:map(select(.b and (.ok|not)))|length,
       missed_both:map(select(.a and .b and (.ok|not)))|length}]'
