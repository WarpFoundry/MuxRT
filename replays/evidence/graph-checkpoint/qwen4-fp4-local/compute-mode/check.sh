#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mm=../../../../../extensions/mixed-moe
panel=../../../../benchmarks/decoder_panel
worker=$(awk '$2=="deploy/package/worker"{print $1}' binaries.sha256)
jq -c . lengths.json |cmp - "$mm/matrix/lengths.json"
jq -es --slurpfile expected "$mm/matrix/lengths.json" '
    first.id=="before" and last.id=="after" and first.ok==last.ok and
    first.ok.token_ids==$expected[0][0] and .[1].delta=={index:0,token_id:$expected[0][1][0]} and
    all(.[1:-1][];.id=="interrupt") and
    ([.[]|select(.cancel_requested==true)]|length)==1 and
    ([.[]|select(.error_kind=="cancelled")]|length)==1
' cancel.json >/dev/null
jq -ce '.samples[]|{ok:.full},{partial:.first},{partial:.second},{ok:.resumed}' resume.json |
    jq -es --arg worker "$worker" --arg model Qwen4-35B-A3B-FP4-Local --argjson scored true \
       -f "$panel/resume.jq" |cmp - resume.json
gzip -dc router.jsonl.gz |jq -es -f ../joint-prefill/picks.jq |
    jq -e --slurpfile a ../gb206-replay/first-questions.json --slurpfile b ../gb206-replay/second-questions.json \
        --slurpfile labels ../routed-batches/questions-tokens.json '
    . as $pred | $labels[0].rows as $rows |
    if ($rows|map(first))!=($a[0]|map(first)) or ($rows|map(first))!=($b[0]|map(first)) or ($rows|length)!=384
    then error("order") else . end |
    [range(384) as $q|$rows[$q][1] as $y|
       {ok:($pred[$q]==$y),a:($a[0][$q][1]==$y),b:($b[0][$q][1]==$y)}] |
    [(map(select(.ok))|length),(map(select((.ok|not) and .a))|length),
     (map(select((.ok|not) and .b))|length),(map(select((.ok|not) and .a and .b))|length)]==[241,22,18,14]'
# Check that strict failures remain visible alongside the diagnostic replay.
jq -es --slurpfile delta delta.jsonl '
    [16,127,128,129,256,511,512,513,1009] as $sizes |
    length==9 and
    ([to_entries[] | select(.value.error!=null) | $sizes[.key]]==($delta|map(.prompt))) and
    all(.[]; if .error then .error=="incremental logits differ from full recomputation"
        else .verified_width==248320 and .verified_positions==3 and (.token_ids|length)==3 end) and
    ($delta|map(.prompt)==[127,128,129,256,511,1009]) and
    all($delta[]; .same_schedule_exact==true and .history==.prompt+1 and .step==512 and
         .width==248320 and .different_scores==.width) and
    ([$delta[]|select(.incremental_id!=.recomputed_id)|.prompt]==[127,256])
' recomputed.jsonl
