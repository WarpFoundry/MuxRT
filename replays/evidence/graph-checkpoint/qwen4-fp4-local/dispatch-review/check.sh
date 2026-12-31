#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
reference(){ gzip -dc ../routed-activation/speed1.jsonl.gz |jq -cS 'del(.ms,.elapsed_ms)'; }
for run in base1 opt1 multi1 compact1 mx1 attn1 tile1 full1; do
    gzip -dc "$run.jsonl.gz" |jq -cS 'del(.ms,.elapsed_ms)'|cmp - <(reference)
    gzip -dc base1.jsonl.gz "$run.jsonl.gz" |jq -es --arg run "$run" \
        --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) \
        -f ../matrix-prefill/speed.jq | jq -r --arg run "$run" \
        '[$run,.[].trial.first_ms,.[2].faster]|@tsv'
done
jq -es 'length==5 and all(.[];(.token_ids|length)==1 and .ms[0]>0)' trace.jsonl >/dev/null
gzip -dc control.tsv.gz |awk '
NF!=5 || $1<prev || $2<$1 {bad=1;exit}
{prev=$1}
$5=="@copy" && $4==2 && $3==993280 {++n;next}
n>=1 && n<=4 {
    if ($5~/tensor_waveILb0/) a[n]+=$2-$1
    else if ($5~/tensor_waveILb1/) b[n]+=$2-$1
    else if ($5~/mx_span4grid/) m[n]+=$2-$1
    else if ($5~/span_attention/) h[n]+=$2-$1
    else if ($5~/advance_delta/) d[n]+=$2-$1
}
END {
    if(bad || n!=5)exit 1
    for(i=1;i<=4;i++) {
        if(!a[i] || !b[i] || !m[i] || !h[i] || !d[i])exit 1
        print i+1,a[i]/1e6,b[i]/1e6,m[i]/1e6,h[i]/1e6,d[i]/1e6
    }
}'
{
    for file in ../routed-activation/candidate.jsonl.gz split.jsonl.gz; do
        gzip -dc "$file" |jq -es -f ../joint-prefill/picks.jq
    done
} |jq -es --slurpfile a ../gb206-replay/first-questions.json \
    --slurpfile b ../gb206-replay/second-questions.json \
    --slurpfile labels ../routed-batches/questions-tokens.json '
    if length!=2 or any((.[], $a[0], $b[0], $labels[0].rows);length!=384)
    then error("incomplete development panel") else . end |
    if ($labels[0].rows|map(first))!=($a[0]|map(first)) or ($a[0]|map(first))!=($b[0]|map(first))
    then error("development row order mismatch") else . end |
    . as $runs |
    [range(2) as $i |
      [range(384) as $q | $labels[0].rows[$q][1] as $y |
        {ok:($runs[$i][$q]==$y), a:($a[0][$q][1]==$y), b:($b[0][$q][1]==$y),
         prior:($runs[0][$q]==$y)}] |
      {path:["control","split"][$i],
       correct:map(select(.ok))|length,
       lost:map(select(.prior and (.ok|not)))|length,
       gained:map(select(.ok and (.prior|not)))|length,
       missed_first:map(select(.a and (.ok|not)))|length,
       missed_second:map(select(.b and (.ok|not)))|length,
       missed_both:map(select(.a and .b and (.ok|not)))|length}]'
