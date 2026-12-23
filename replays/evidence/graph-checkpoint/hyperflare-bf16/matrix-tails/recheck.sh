#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
panel=../../../../benchmarks/decoder_panel
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    gzip -dc "local$n.json.gz" >"$work/local$n.json"
    gzip -dc "../rank-reference/$n.candidate.gz" |
        jq -e --slurpfile now "$work/local$n.json" '
            .panel_sha256==$now[0].quality_sha and .tokenizer==$now[0].tokenizer and
            [.answers[]|[.id,.token,.logprob]]==[$now[0].rows[]|[.id,.token,.score]]' >/dev/null
    jq -se 'map([.first,.repeat]|map(map(del(.arrival_ns))))|.[0]==.[1]' \
        "$work/local$n.json" "../tied-allocation/local$n.json" >/dev/null
done
rc=0
bash "$panel/check-sequential.sh" --fresh ../rebuilt-cores "$work" >"$work/result" || rc=$?
[[ $rc == 1 ]]
cmp "$work/result" sequential.json
for n in 0.8 2 4; do
    for mode in default plan; do
        gzip -dc "$mode$n.gz" | jq -e -f ../../../../../extensions/hybrid-cuda/check-fragments.jq |
            jq -e '.requests==16 and .changed==[]' >/dev/null
    done
    gzip -dc "../two-sessions/$n.json.gz" "default$n.gz" |
        jq -se 'length==2 and (map([.cases,.base,.pairs[].ok])|unique|length)==1' >/dev/null
done
gzip -dc tail4.gz | jq -se '
    def valid:
        length==160 and all(to_entries[];
            .value.length==(128+(.key/10|floor)) and .value.warmup==(.key%10<2) and
            (.value.response | (.ids|length)==1 and (.token_logprobs|length)==1 and
             (.arrival_ns|length)==1 and (.arrival_ns[0]|type=="number" and .>0)));
    def times:
        map(select(.warmup|not)) | group_by(.length) |
        map(map(.response.arrival_ns[0]) | sort | (.[3]+.[4])/2000000);
    def outputs: map(del(.response.arrival_ns));
    if length!=4 or (all(.[];valid)|not) or
        (.[0]|outputs)!=(.[3]|outputs) or (.[1]|outputs)!=(.[2]|outputs)
    then error("invalid or unstable length sweep") end |
    . as $raw | map(times) as $t |
    [range(16) as $i | {length:128+$i,
        standard:[$t[0][$i],$t[3][$i]],matrix:[$t[1][$i],$t[2][$i]],
        changed_ids:([range(10*$i;10*$i+10) as $j |
            select($raw[0][$j].response.ids!=$raw[1][$j].response.ids)]|length)}]
'
