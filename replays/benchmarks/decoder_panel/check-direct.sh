#!/usr/bin/env bash
# Compare direct, sharded checkpoint imports with both previously measured graph imports.
set -euo pipefail
grants=
if [[ ${1:-} == --check-grants ]]; then
    grants=$(realpath -e "${2:?new report directory}")
    [[ -d $grants ]] || exit 2
    shift 2
fi
resume=false
if [[ -n $grants && ${1:-} == --check-resume ]]; then
    resume=true
    shift
fi
[[ $# == 5 ]] || { echo 'expected [--check-grants REPORT_DIR [--check-resume]] HOST CHECKPOINT PROMPTS QUESTIONS PAIRED_DIR' >&2; exit 2; }
host=$(realpath -e "$1")
source_dir=$2 prompts=$3 questions=$4 paired=$5
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
digest() { sha256sum <"$1" | cut -d' ' -f1; }
host_sha=$(digest "$host")
grep -Fxq "$host_sha  host" "$paired/sha256.txt"
jq -er '.local_source_sha256|to_entries|select(length>0)[]|
    if (.key|test("^[a-zA-Z0-9_.-]+$")) and (.value|test("^[a-f0-9]{64}$"))
    then "\(.value)  \(.key)" else error("invalid source digest") end' "$prompts" >"$work/source"
(cd "$source_dir" && sha256sum -c - <"$work/source") >&2
PATH=$(dirname "$host") "$host" import "$source_dir" "$work/model" --context-tokens 1024 --max-sessions 1 >&2
name=$(jq -er .model "$work/model/package/muxrt_model.json")
worker_sha=$(digest "$work/model/package/worker")
for kind in pt2 onnx; do
    grep -Fxq "$worker_sha  $kind/worker" "$paired/sha256.txt" || {
        echo "direct worker differs from $kind" >&2
        exit 1
    }
done
jq -c --arg name "$name" --slurpfile panel "$questions" '
    def request($ids;$n): {model:$name,task:"generate",input:{input_ids:$ids,max_new_tokens:$n,
        temperature:0,top_k:1,return_logprobs:true}};
    ([.samples[]|request(.prompt;16)] + [$panel[0].rows[]|request(.tokens;1)]) |
    (. + reverse) | to_entries[] | .value + {id:(.key|tostring)}
' "$prompts" | PATH=$(dirname "$host") "$host" stream "$work/model/deploy.json" --reuse >"$work/raw"
for kind in pt2 onnx; do
    trace=$paired/$kind
    jq -es --arg ps "$(digest "$prompts")" --arg qs "$(digest "$questions")" \
        --slurpfile t "$trace/first.json" --slurpfile q "$trace/quality.json" '
        ([$t[0].samples[].local | [.ids,.token_logprobs]] +
         [$q[0].samples[] | [[.local],[.local_logprob]]]) as $expected |
        ($t|length)==1 and ($q|length)==1 and $t[0].panel_sha256==$ps and $q[0].panel_sha256==$qs and
        ($t[0].samples|length)==30 and ($q[0].samples|length)==384 and
        all($expected[:30][]; (.[0]|length)==16 and (.[1]|length)==16) and
        map([.ok.token_ids,.ok.token_logprobs])==($expected+($expected|reverse))' "$work/raw" >/dev/null
done
if [[ -n $grants ]]; then
    hybrid=$(realpath -e "$(dirname "$0")/../../../extensions/hybrid-cuda")
    if [[ $resume == true ]]; then
        bash "$(dirname "$0")/check-resume.sh" "$host" "$work/model" --scores >"$grants/resume-direct.json"
    fi
    bash "$hybrid/check-windows.sh" "$host" "$work/model" "$prompts" >"$grants/windows.json"
    bash "$(dirname "$0")/check-panel-windows.sh" "$host" "$work/model" "$questions" >"$grants/panel-windows.json"
    PATH=$(dirname "$host") "$host" import "$source_dir" "$work/dual" --context-tokens 1024 --max-sessions 2 >&2
    cmp "$work/model/package/worker" "$work/dual/package/worker"
    bash "$hybrid/check-fragments.sh" "$host" "$work/dual" "$prompts" >"$grants/fragments.json"
fi
jq -nc --arg host "$host_sha" --arg worker "$worker_sha" --arg replies "$(digest "$work/raw")" \
    --arg prompts "$(digest "$prompts")" --arg questions "$(digest "$questions")" \
    '{host:$host,worker:$worker,replies:$replies,prompts:$prompts,questions:$questions,
      orders:["forward","reverse"],graphs:["pt2","onnx"],positions_per_order:864}'
