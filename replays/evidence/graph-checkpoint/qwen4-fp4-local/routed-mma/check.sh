#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
report(){
    jq -ne --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile lengths ../matrix-routes/lengths.json \
        --slurpfile test "$1" -f report.jq
}
report answers.json | cmp - report.json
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
    awk '$2=="prefill"{t[$1]+=$5;if($3~/project_wave|grouped_wave|tensor_wave|swiglu/) e[$1]+=$5;
         if($3~/tensor_wave/)m[$1]+=$4}
         END{for(n in t)printf "%d %d %.3f %.3f\n",n,m[n],e[n]/1e6,t[n]/1e6}' "${stem}waves.tsv" | sort -n
done
for arm in fix fast;do
    gzip -dc "$arm-trace.jsonl.gz" |jq -es --slurpfile base <(gzip -dc ../packed-scale/grouped-trace.jsonl.gz) '
        def output: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        length==9 and output==($base|output)' >/dev/null
    awk '$2=="prefill"{t[$1]+=$5;c[$1]+=$4}
        END{for(n in c)printf "%d %d %.0f\n",n,c[n],t[n]}' "$arm-waves.tsv" | sort -n |
        cmp - <(jq -r '.[]|[.prompt_tokens,.device.kernels,.device.kernel_sum_ns]|@tsv' "$arm-device.json"|tr '\t' ' '|sort -n)
    awk -v a="$arm" '$2=="prefill" {
         t[$1]+=$5
         if($3~/project_wave|grouped_wave|tensor_wave|repair_gate|swiglu/)e[$1]+=$5
         if($3~/repair_gate/)r[$1]+=$5
    } END{for(n in t)printf "%s %d %.3f %.3f %.3f\n",a,n,r[n]/1e6,e[n]/1e6,t[n]/1e6}' "$arm-waves.tsv" |sort -k2n
done
