#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
report(){
    jq -ne --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile lengths ../matrix-routes/lengths.json \
        --slurpfile test "$1" -f panel.jq
}
report answers.json | cmp - panel.json
if report <(jq 'reverse' answers.json) >/dev/null 2>&1;then exit 1;fi
if report <(jq '.[0][1]=-1' answers.json) >/dev/null 2>&1;then exit 1;fi
gzip -dc trace.jsonl.gz | jq -es --slurpfile ref <(gzip -dc ../packed-scale/grouped-trace.jsonl.gz) '
  def inputs:map([.sample,.warmup,.prompt]);
  if length!=9 or inputs!=($ref|inputs) or
    any(.[];(.result.ids|length)!=16 or (.result.token_logprobs|length)!=16)
  then error("trace inputs or lengths") else
  [range(9) as $i|.[$i] as $a|$ref[$i] as $b|
    {tokens:($a.prompt|length),warmup:$a.warmup,
     equal_ids:($a.result.ids==$b.result.ids),
     equal_scores:($a.result.token_logprobs==$b.result.token_logprobs)}]
  end' | cmp - matches.json
for stem in ../packed-scale/grouped- "";do
    awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c)printf "%d %d %.0f\n",n,c[n],t[n]}' "${stem}waves.tsv" | sort -n |
        cmp - <(jq -r '.[]|[.prompt_tokens,.device.kernels,.device.kernel_sum_ns]|@tsv' "${stem}device.json"|tr '\t' ' '|sort -n)
    awk '$2=="prefill"{t[$1]+=$5;if($3~/prepare_delta|advance_delta|finish_delta|delta_span/) e[$1]+=$5;
         if($3~/prepare_delta/)m[$1]+=$4}
         END{for(n in t)printf "%d %d %.3f %.3f\n",n,m[n],e[n]/1e6,t[n]/1e6}' "${stem}waves.tsv" | sort -n
done
bash trace.sh | cmp - reference.tsv
awk 'NF!=6 || $3!=30 || $4!=30 || $5!=30 || $6<=0{exit 1} END{if (NR!=15)exit 1}' reference.tsv
scores(){
    jq -ne --slurpfile prefix <(gzip -dc ../reference-lengths/prefix.jsonl.gz) \
       --slurpfile short <(gzip -dc ../reference-lengths/short.jsonl.gz) \
       --slurpfile control base.jsonl --slurpfile trial "$1" -f scores.jq
}
scores tiled.jsonl | cmp - scores.json
if scores <(head -22 tiled.jsonl) >/dev/null 2>&1;then exit 1;fi
