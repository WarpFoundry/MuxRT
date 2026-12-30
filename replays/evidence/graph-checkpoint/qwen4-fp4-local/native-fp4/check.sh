#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmp full.sha256 ../projection-span/full.sha256
jq -e --slurpfile dev ../routed-batches/questions-tokens.json --slurpfile hold ../routed-batches/holdout-tokens.json '
  length==768 and .==(($dev[0].rows+$hold[0].rows)|map([.[0],.[3]]))' answers.json >/dev/null
for arm in control native packaged;do
    src=$arm
    if [[ $arm == control ]];then src=../projection-span/final;fi
    gzip -dc "$src.jsonl.gz" |jq -es --slurpfile ref <(gzip -dc ../projection-span/final.jsonl.gz) '
      def seq: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
      length==9 and seq==($ref|seq)' >/dev/null
    awk '$2=="prefill"{n[$1]+=$4;t[$1]+=$5}
         END{for(i in t)printf "%d %d %.0f\n",i,n[i],t[i]}' "$src.tsv"|sort -n |
        cmp - <(jq -r '.[]|[.prompt_tokens,.device.kernels,.device.kernel_sum_ns]|@tsv' "$src.json"|tr '\t' ' '|sort -n)
    awk -v a="$arm" '{
        k=$1" "$2
        total[k]+=$5
        if ($3~/grouped_wave|project_wave/) {expert[k]+=$5;calls[k]+=$4}
    } END{for(k in total)printf "%s %s %d %.3f %.3f\n",a,k,calls[k],expert[k]/1e6,total[k]/1e6}' "$src.tsv" |sort -k2n -k3
done
worker=$(awk '$2=="fat/package/worker"{print $1}' binaries.sha256)
test "${#worker}" = 64
awk -v want="$worker" '$2~/\/worker$/{n++;if($1!=want)exit 1} END{if(n!=2)exit 1}' rebuilt.sha256
jq -e --slurpfile ref ../compact-greedy/resume.json --arg worker "$worker" '
    .worker_sha256==$worker and .scored and .samples==$ref[0].samples and
    (.samples|length)==5 and all(.samples[];.full==.resumed)' resume.json >/dev/null
gzip -dc service.jsonl.gz | jq -es -f ../request-pressure/pressure.jq | cmp - pressure.json
gzip -dc service.jsonl.gz |
    jq -es --slurpfile base <(gzip -dc ../compact-greedy/compact1.jsonl.gz) \
        --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq |
    cmp - service.json
bash grade.sh | jq -s . | cmp - grades.json
