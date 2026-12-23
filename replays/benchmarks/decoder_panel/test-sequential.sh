#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ref=../../evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
bash "$ref/prepare-client.sh" "$work"
expect() {
    local code=0
    bash check-sequential.sh "$2" >"$work/result" || code=$?
    [[ $code == "$1" ]] || { echo "expected $1, got $code" >&2; exit 1; }
}
expect 1 "$ref"
jq -e '(.scores_stable|not) and
    [.models[].score_drift.peer.questions]==[[4896],[4900,4691]] and
    all(.models[]; .score_drift.local=={questions:[],timing_cases:[]})' "$work/result" >/dev/null
jq -e '(.pass==false) and ([.models[].lost|length]==[2,4]) and
    ([.models[].misses|length]==[2,6])' "$work/result" >/dev/null
for size in 2 4; do cp "$ref/peer$size.json" "$work/local$size.json"; done
expect 0 "$work"
jq '(.rows[] |= (.reverse_score=.score)) | .repeat[5].token_logprobs[0]-=0.1' \
    "$ref/peer4.json" >"$work/local4.json"
expect 0 "$work"
jq -e '.models[1].score_drift.local=={questions:[],timing_cases:[5]} and
       (.models[1].scores_stable|not)' "$work/result" >/dev/null
jq '(.rows[] | select(.answer==.token)) |= (.token+=1 | .reverse=.token)' "$ref/peer4.json" >"$work/local4.json"
expect 1 "$work"
jq -e '.models[0].pass and (.models[1].lost|length)==189 and (.models[1].misses|length)==0' "$work/result" >/dev/null
jq '.repeat[].arrival_ns[15] += 1000000' "$ref/peer4.json" >"$work/local4.json"
expect 1 "$work"
jq -e '.models[0].pass and (.models[1].misses|length)==3' "$work/result" >/dev/null
for mutation in '.rows[1].id=.rows[0].id' '.first[0].arrival_ns[0]=0' \
    '.repeat[0].ids[0]+=1' '.quality_sha="other"' '.rows[0].score=null' \
    '.rows[0].reverse+=1' '.after[0]=1' '.repeat|=.[1:]'; do
    jq "$mutation" "$ref/peer4.json" >"$work/local4.json"
    expect 2 "$work" 2>"$work/error"
done

# A fresh run cannot erase an archived correct answer or accept score drift.
for size in 2 4; do
    mkdir -p "$work/fresh/$size"
    jq '(.rows[]|.reverse_score)=0 | (.rows[]|.score)=0 |
        .first as $first | .repeat=$first' "$ref/peer$size.json" >"$work/local$size.json"
    cp "$work/local$size.json" "$work/fresh/$size/peer$size.json"
done
fresh() {
    local rc=0
    bash check-sequential.sh --fresh "$work/fresh" "$work" >"$work/result" || rc=$?
    [[ $rc == "$1" ]]
}
fresh 0
jq '.rows[0].score=-1' "$work/local2.json" >"$work/fresh/2/peer2.json"
fresh 1
jq -e '.models[0]|(.scores_stable|not) and .lost==[] and .archived_lost==[]' "$work/result" >/dev/null
jq '(.rows[]|select(.token==.answer)) |= (.token+=1 | .reverse=.token)' \
    "$work/local2.json" >"$work/fresh/2/peer2.json"
cp "$work/fresh/2/peer2.json" "$work/local2.json"
fresh 1
jq -e '.models[0]|.scores_stable and .lost==[] and (.archived_lost|length)==130' "$work/result" >/dev/null
jq '.tokenizer="different"' "$work/local2.json" >"$work/fresh/2/peer2.json"
fresh 2 2>"$work/error"

# Two processes can each repeat exactly and still disagree across restarts.
restart() {
    local rc=0
    bash check-restarts.sh "$work/local4.json" "$work/restart.json" >"$work/check" || rc=$?
    [[ $rc == "$1" ]]
}
cp "$work/local4.json" "$work/restart.json"
restart 0
jq '.rows[1].score=-1 | .rows[1].reverse_score=-1 |
    .rows[2].token+=1 | .rows[2].reverse=.rows[2].token |
    .first[3].ids[0]+=1 | .first[4].token_logprobs[0]-=1 |
    .repeat=.first' "$work/local4.json" >"$work/restart.json"
restart 1
jq -e '.within==[[],[]] and (.question_ids|length)==1 and (.question_scores|length)==1 and
       .timing_ids==[3] and .timing_scores==[4] and (.pass|not)' "$work/check" >/dev/null
jq '.rows[0].answer+=1' "$work/local4.json" >"$work/restart.json"
restart 2 2>"$work/error"
# A well-formed change in a reverse pass is a failing measurement.
jq '.rows[2].reverse+=1 | .repeat[5].ids[0]+=1' "$work/local4.json" >"$work/restart.json"
restart 1
jq -e '(.pass|not) and (.question_ids|length)==1 and .timing_ids==[5]' "$work/check" >/dev/null
if jq -se -f validate-sequential.jq "$work/local4.json" "$work/restart.json" 2>/dev/null; then exit 1; fi
jq '.rows[2].reverse=null' "$work/local4.json" >"$work/restart.json"
restart 2 2>"$work/error"
