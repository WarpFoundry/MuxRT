#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
jq -se '
    all(.[];length==10 and (map(.elements)|add)==9437184) and
    (map(map([.span,.theta,.elements]))|unique|length)==1 and
    (.[0]|map(.different)|add)==32702 and all(.[1][];.different==0)
' native-rotary.json graph-rotary.json >/dev/null
jq -e '.checkpoints.pt2==.checkpoints.onnx and (.checkpoints.pt2|length)==3' manifest4.json >/dev/null
for n in 2 4; do
    gzip -dc "$n.answers.gz" >"$work/answers"
    gzip -dc "../stage-tails/pt2$n.json.gz" >"$work/before"
    jq -cse --arg size "$n" '
      .[0] as $run|.[1].rows as $c|.[2:] as $peers|$run.answers as $x|
      if length!=4 or ($x|length)!=384 or [$x[].id]!=[$c[].id] or
          any(.[1:][];.quality_sha!=$run.panel_sha256 or .tokenizer!=$run.tokenizer or
             [.rows[]|[.id,.answer]]!=[$c[]|[.id,.answer]]) or
          any(range(384); . as $i|($x[$i].correct!=($x[$i].token==$c[$i].answer)) or
              ($x[$i].logprob|type!="number" or .>0 or (isfinite|not)))
      then error("invalid answer trace") else
        {size:$size,correct:([$x[]|select(.correct)]|length),
         lost:[range(384) as $i|select(($x[$i].correct|not) and
             any($peers[];.rows[$i]|.token==.answer or .reverse==.answer))|$x[$i].id],
         regressed:[range(384) as $i|select(($x[$i].correct|not) and
             ($c[$i]|.token==.answer))|$x[$i].id],
         changed:([range(384) as $i|select($x[$i].token!=$c[$i].token)]|length)}
      end' "$work/answers" "$work/before" "../direct-2b-4b/peer$n.json" "../rebuilt-cores/$n/peer$n.json"
done >"$work/quality"
diff -u quality.jsonl "$work/quality"
for kind in pt2 onnx; do
    gzip -dc "$kind.json.gz" >"$work/$kind"
    jq -se '([.[0].answers[]|[.id,.token,.logprob]]==[.[1].rows[]|[.id,.token,.score]])' \
        "$work/answers" "$work/$kind" >/dev/null
    peer=../rebuilt-cores/4/peer4.json
    jq -se -f ../../../../benchmarks/decoder_panel/validate-sequential.jq "$work/$kind" "$peer" |
        jq -e '.local=={questions:[],timing_cases:[]}' >/dev/null
    jq -se -f ../direct-2b-4b/solo.jq "$work/$kind" "$peer" |
        jq -c --arg kind "$kind" '{kind:$kind,local:.local.timings,peer:.peer.timings,lost,
          slower:[.matches[]|select(.first_ok==false or .decode_ok==false)]}'
done >"$work/timing"
jq -se 'map(del(.first[].arrival_ns,.repeat[].arrival_ns))|unique|length==1' "$work/pt2" "$work/onnx" >/dev/null
diff -u timing.jsonl "$work/timing"
