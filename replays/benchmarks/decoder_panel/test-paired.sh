#!/usr/bin/env bash
# Synthetic changes verify rejection without a running GPU service.
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$work"
jq -n '{samples:[range(30)|{prompt:[range([16,128,512][.%3])],warmup:(.<6)}],
    local_source_sha256:{"tokenizer.json":("f"*64)}}' >prompts
jq -n '{tokenizer:("f"*64),letters:{A:32,B:33},rows:[range(384)|{id:.,answer:"A"}]}' >labels
jq --arg sha "$(sha256sum prompts|cut -d" " -f1)" '
    def trace: {token_logprobs:[range(16)|-1.5],ids:[range(16)],arrival_ns:[range(1;17)]};
    {text_tokenizer_sha256:("f"*64),greedy_verified:true,clamps_before:[0,0,0],clamps_after:[0,0,0],mode:"timing",panel_sha256:$sha,peer:"1234",samples:(.samples|to_entries|
      map({case:.key,local_first:(.key%2==0),warmup:.value.warmup,length:(.value.prompt|length),
        local:trace,peer:trace}))}' prompts >first
jq --arg sha "$(sha256sum labels|cut -d" " -f1)" '
    {text_tokenizer_sha256:("f"*64),greedy_verified:true,clamps_before:[0,0,0],clamps_after:[0,0,0],mode:"quality",panel_sha256:$sha,peer:"1234",
     samples:[.rows[]|{id,answer:32,local:32,peer:32,local_logprob:-1,peer_logprob:-2}]}' labels >answers
judge() { "$here/paired.sh" prompts labels first "$1" "$2" >report; }
judge first answers
# Require both passes on new captures, while preserving archived reports.
strict() { "$here/paired.sh" --require-reverse prompts labels first "$1" "$2" >report; }
if strict first answers 2>error; then exit 1; fi
test ! -s report
jq '.samples[] |= (.reverse=del(.id,.answer))' answers >complete
strict first complete
for mutation in 'del(.samples[8].reverse)' '.samples[8].reverse.local=33' '.samples[8].reverse.peer_logprob=null'; do
    jq "$mutation" complete >broken
    if judge first broken 2>error; then exit 1; fi
    test ! -s report
done
jq '.samples[1].reverse.peer_logprob-=0.1' complete >changed
jq '.samples[5].local.token_logprobs[7]-=0.5' first >timed
if strict timed changed; then exit 1; fi
jq -e '.timing_ok and (.quality_ok|not) and .score_drift.peer.questions==[1] and .score_drift.local.timing_cases==[5]' report
jq '.samples[0].local=33|.samples[1].peer=33' answers >tie
if judge first tie; then exit 1; fi
jq -e '.quality.lost==[0] and .quality.gained==[1] and (.quality_ok|not)' report
jq '(.samples[6:][]|.local.arrival_ns[15])+=1' first >slower
if judge slower answers; then exit 1; fi
jq -e '.quality_ok and (.timing_ok|not)' report
jq 'del(.samples[1].peer_logprob)' answers >bad
if judge first bad 2>error; then exit 1; fi
grep -q "answer or identity mismatch" error
for mutation in 'del(.text_tokenizer_sha256)' '.text_tokenizer_sha256=("a"*64)' '.clamps_after[1]=1' 'del(.greedy_verified)' '.samples[0].local.ids[0]=1' '.samples[2].local_first=false' \
                '.samples[1].local.token_logprobs[0]=null' '.samples[2].peer.token_logprobs[1]=1' \
                '.samples[7].peer.arrival_ns[0]=99' '.panel_sha256=""' '.peer="self"'; do
    jq "$mutation" first >bad
    if judge bad answers 2>error; then exit 1; fi
    test -s error
done
mkdir pt2 onnx
count=0
for dir in pt2 onnx; do
    cp answers "$dir/quality.json"
    for name in first repeat; do
        ((++count))
        jq --argjson n "$count" '.samples[0].local.arrival_ns[15]+=$n' first >"$dir/$name.json"
    done
    jq '{source_sha256:.panel_sha256,samples:[.samples[]|
        {case,length,warmup,id:.local.ids[0],stream_ns:500000}]}' first >"$dir/device.json"
done
jq '{panel_sha256,samples:[.samples[]|{id,token:.local}]}' answers >source
both() { "$here/paired-graphs.sh" prompts labels pt2 onnx source >report; }
both
jq -e '.onnx.device_ms[2].ms==0.5 and .quality_ok and .timing_ok' report
strict_graphs() { "$here/paired-graphs.sh" --report-peer-drift --require-reverse prompts labels pt2 onnx source >report; }
if strict_graphs 2>error; then exit 1; fi
test ! -s report
cp complete pt2/quality.json
cp complete onnx/quality.json
strict_graphs
for name in first repeat; do
    cp "onnx/$name.json" "save-$name"
    jq '.samples[8].peer.token_logprobs[4]-=0.1' "save-$name" >"onnx/$name.json"
done
if strict_graphs; then exit 1; fi
jq -e '.cross_timing_drift.peer==[8] and (.quality_ok|not) and .onnx.quality_ok' report
for name in first repeat; do mv "save-$name" "onnx/$name.json"; done
cp changed onnx/quality.json
if strict_graphs; then exit 1; fi
jq -e '.peer_score_drift==[1] and (.quality_ok|not) and .onnx.score_drift.peer.questions==[1]' report
cp answers pt2/quality.json
for field in local_logprob peer_logprob; do
    jq --arg field "$field" '.samples[17][$field]-=0.5' answers >onnx/quality.json
    if both 2>error; then exit 1; fi
    grep -Fq "graph sources disagree on question 17 fields $field" error
    test ! -s report
    rc=0
    "$here/paired-graphs.sh" --report-peer-drift prompts labels pt2 onnx source >report 2>error || rc=$?
    if [[ $field == peer_logprob ]]; then
        test "$rc" = 1
        jq -e '.peer_score_drift==[17] and (.quality_ok|not) and .timing_ok' report
        jq ".samples[23].local_logprob-=0.2" onnx/quality.json >tmp && mv tmp onnx/quality.json
        rc=0
        "$here/paired-graphs.sh" --report-peer-drift prompts labels pt2 onnx source >report 2>error || rc=$?
        test "$rc" -gt 1
        test ! -s report
    else
        test "$rc" -gt 1
        test ! -s report
    fi
done
cp answers onnx/quality.json
jq '.samples[0].local=33|.samples[0].peer=33' answers >pt2/quality.json
cp pt2/quality.json onnx/quality.json
if both; then exit 1; fi
jq -e '.original.lost==[0] and .pt2.quality_ok and (.quality_ok|not)' report
cp answers pt2/quality.json
cp answers onnx/quality.json
cp source good
jq '.samples[0].id=1' good >source
if both 2>error; then exit 1; fi
grep -q "source prediction missing" error
mv good source
cp tie onnx/quality.json
if both 2>error; then exit 1; fi
grep -q 'graph sources disagree' error
cp tie pt2/quality.json
if both; then exit 1; fi
jq -e '.timing_ok and (.quality_ok|not)' report
jq '.samples[8].id=1' pt2/device.json >onnx/device.json
if both 2>error; then exit 1; fi
grep -q 'unmatched device intervals' error
cp pt2/first.json onnx/repeat.json
if both 2>error; then exit 1; fi
grep -q 'timing run reused' error

# Same worker across restarts. A previously correct peer answer remains
# required even if the current peer has stopped producing it.
repeat_quality() { "$here/repeat-quality.sh" labels source "$@" >report; }
repeat_quality answers answers
jq '.samples[0].peer=33' answers >drift
if repeat_quality answers drift; then exit 1; fi
jq -e '.unstable_peer==[0] and .unstable_local==[] and .lost==[]' report
jq '.samples[0].token=33' source >tmp && mv tmp source
jq '.samples[0].local=33' drift >current
jq '.samples[0].local=33' answers >previous
if repeat_quality current previous; then exit 1; fi
jq -e '.lost==[0] and .required==384 and .peer_correct==[383,384]' report
if repeat_quality current drift; then exit 1; fi
jq -e '.unstable_local==[0] and .lost==[]' report
for edit in '.samples|=reverse' '.clamps_after[0]=1' '.panel_sha256="bad"' '.samples[0].peer_logprob=1'; do
    jq "$edit" answers >bad
    if repeat_quality answers bad 2>error; then exit 1; fi
    test ! -s report
done

# Old workers can disagree. Only their verified independent peer positives
# constrain the current build. Live repeats retain the stricter check above.
archive() { "$here/archive-quality.sh" labels source "$@" >report; }
if archive current previous; then exit 1; fi
jq -e '.lost==[0] and .historical_only==[0] and .required==384' report
archive drift previous
jq -e '.lost==[] and .historical_only==[0]' report
if archive current drift previous; then exit 1; fi
jq -e '.lost==[0] and .prior_captures==2' report
if archive current 2>error; then exit 1; fi
for edit in '.samples|=reverse' '.clamps_after[0]=1' '.peer="self"' '.greedy_verified=false' '.samples[0].peer_logprob=1'; do
    jq "$edit" answers >bad
    if archive current bad 2>error; then exit 1; fi
    test ! -s report
done

# Split-window timings use a self peer, with exact ID and score agreement.
jq '.peer="self"|.mode="windows"|.self_prefill_chunk=127' first >windows
jq -es -f "$here/windows.jq" windows >report
jq -e '.[0].cap==127 and .[0].buckets[2].tokens==512' report
if judge windows answers 2>error; then exit 1; fi
for mutation in '.self_prefill_chunk=0' '.peer="1234"' '.mode="timing"' \
                '.samples[5].peer.ids[0]+=1' '.samples[3].local.token_logprobs[3]-=1' \
                '.samples[7].peer.arrival_ns|=reverse' '.samples[1].local_first=true' \
                '.samples[3].peer.ids[0]=7|.samples[3].local.ids[0]=7'; do
    jq "$mutation" windows >bad
    if jq -es -f "$here/windows.jq" windows bad >report 2>error; then exit 1; fi
    test ! -s report
done

# The diagnostic must fail even if all losses occur on variable peer answers.
profile() { "$here/profile-quality.sh" labels source "$@" >report; }
if profile current previous previous; then exit 1; fi
jq -e '.overall=={required:384,lost:[0]} and .always=={required:383,lost:[]} and
       .intermittent=={required:1,lost:[0]} and .source_only.required==0 and
       .peer_misses==[{captures:2,lost:[]},{captures:1,lost:[0]}]' report
profile drift previous
jq -e '.overall.lost==[]' report
jq '.samples[1].peer=33|.samples[1].local=33|.samples[2].local=33' answers >other
if profile other other; then exit 1; fi
jq -e '.source_only.lost==[1] and .always.lost==[2] and .overall.lost==[1,2]' report
if profile current bad 2>error; then exit 1; fi
test ! -s report

# The current engine must retain every correct answer in both directions.
# A legacy forward-only file is valid. A partially written reverse sweep is not.
jq '.samples[] |= (.reverse=del(.id,.answer))' current >both
jq '.samples[0].reverse.peer=32' both >backward
if archive current backward; then exit 1; fi
jq -e '.lost==[0] and .historical_only==[0]' report
jq '.samples[0].local=32' both >forward_only
if archive forward_only previous; then exit 1; fi
jq -e '.lost==[0]' report
if repeat_quality both backward; then exit 1; fi
jq -e '.unstable_peer==[0] and .peer_correct==[383,384]' report
for edit in 'del(.samples[0].reverse)' '.samples[0].reverse=null'     '.samples[0].reverse.local_logprob=1' '.samples[0].reverse.peer=-1'; do
    jq "$edit" both >bad
    if archive current bad 2>error; then exit 1; fi
    test ! -s report
done
