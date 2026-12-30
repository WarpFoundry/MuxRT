#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash report.sh | cmp - report.json
jq -e --slurpfile ref ../gb206-replay/report.json --slurpfile lengths lengths.json '
  . as $runs |
  all(range(2); . as $i | $ref[0][$i+1] as $r | $runs[$i] |
    .split==$r.split and .base_correct==$r.correct.a16 and
    .first.base_misses==$r.first_vs_a16.left_only and
    .second.base_misses==$r.second_vs_a16.left_only and
    .both.base_misses==$r.repeated_losses_a16 and
    .base_correct-(.lost|length)+(.gained|length)==.trial_correct and
    (.lost+.gained+.changed_wrong|unique|length)==.changed_ids and
    (.first.trial_misses+.second.trial_misses|unique)==(.either.trial_misses|sort) and
    (.lost+.gained+.changed_wrong - ($lengths[0][$i]|map(select(.[1]>=128)|.[0])) | length)==0)' report.json >/dev/null
for i in 0 1;do
    split=questions
    if [[ $i == 1 ]];then split=holdout;fi
    jq -e --slurpfile ref "$split.json" --argjson i "$i" '
        .[$i]|map(.[0])==($ref[0]|map(.[0])) and all(.[];
            length==2 and (.[1]|type=="number" and .>0 and floor==.)) and
            (map(select(.[1]>=128))|length)==309' lengths.json >/dev/null
done
gzip -dc errors.jsonl.gz | jq -es '
    group_by([.path,.count])|map(
      if length!=(if .[0].path=="scatter" then .[0].count else 1 end) or
         any(.[]; .changed>.elements or .changed<0 or (.rel_l2|isfinite|not))
      then error("invalid drift sample") else
        [.[0].path,.[0].count,(map(.changed)|add),(map(.rel_l2)|max)] end)' | cmp - drift.json
jq -e --arg worker "$(awk '$2=="mma/package/worker"{print $1}' binaries.sha256)" '
    .worker_sha256==$worker and .scored and
    [.samples[].length]==[16,128,512,513,1009] and
    all(.samples[];.full==.resumed)' resume.json >/dev/null
gzip -dc trace.jsonl.gz | jq -es --slurpfile base <(gzip -dc ../route-tails/tail-trace.jsonl.gz) '
    def key: map([.round,.sample,.warmup,.prompt]);
    if length!=9 or key!=($base|key) or any(.[];
        (.result.ids|length)!=16 or (.result.token_logprobs|length)!=16)
    then error("unexpected trace input") else
      [to_entries[]|.key as $i|.value|
        [(.prompt|length),.result.ids==$base[$i].result.ids,
          .result.token_logprobs==$base[$i].result.token_logprobs]] end' | cmp - outputs.json
awk '$2=="prefill"{c[$1]+=$4;t[$1]+=$5} END{for(n in c) printf "%d %d %.0f\n",n,c[n],t[n]}' \
    waves.tsv | sort -n |
    cmp - <(jq -r '.[]|"\(.prompt_tokens) \(.device.kernels) \(.device.kernel_sum_ns)"' device.json)
for f in ../route-tails/tail-waves.tsv waves.tsv;do
    awk '$2=="prefill" && $3~/grouped_wave|project_wave|expert_matrix/{c[$1]+=$4;t[$1]+=$5}
        END{for(n in c) printf "%d %d %.3f\n",n,c[n],t[n]/1e6}' "$f" | sort -n
done
