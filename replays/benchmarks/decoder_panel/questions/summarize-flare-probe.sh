#!/usr/bin/env bash
# One-token diagnostic, never emit a paired release verdict.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected PANEL.json PROBE.jsonl MUXRT.jsonl' >&2;exit 2; }
here=$(dirname "$(realpath -e "$0")")
control=$(bash "$here/summarize-q4.sh" "$1" "$3")
jq -ne --argjson control "$control" --arg raw "$(sha256sum <"$2"|cut -d' ' -f1)" \
  --slurpfile p "$1" --slurpfile f "$2" --slurpfile m "$3" '
def token:
  if type=="string" and test("^token_id:[0-9]+$") then
    ltrimstr("token_id:")|tonumber|if .<248320 then . else error("outside vocabulary") end
  else error("missing token ID") end;
if ($f|length)!=384 then error("incomplete diagnostic") else
[range(384) as $i | $p[0].rows[$i] as $r | $f[$i] as $frow |
 $frow.response as $res | $res.choices[0].logprobs as $lp |
 if $frow.id!=$r.id or $frow.prompt!=$r.tokens or $res.error!=null or
    ($res.choices|length)!=1 or $res.usage.prompt_tokens!=($r.tokens|length) or
    $res.usage.completion_tokens!=1 or $res.timings.prompt_n!=($r.tokens|length) or
    $res.timings.predicted_n!=1 or $res.timings.cache_n!=0 or ($res.timings.draft_n//0)!=0 or
    ($lp.tokens|length)!=1 or ($lp.token_logprobs|length)!=1 or
    ($lp.top_logprobs|length)!=1 or ($lp.top_logprobs[0]|length)!=5
 then error("bad accounting for \($r.id)") else
 ($lp.tokens[0]|token) as $sample |
 ($lp.top_logprobs[0]|to_entries|map({id:(.key|token),score:.value})|sort_by(-.score,.id)) as $top |
 if any($top[];(.score|type)!="number" or .score>0 or .score<=-9999) or
    ($lp.token_logprobs[0]|type)!="number" or $lp.token_logprobs[0]>$top[0].score or
    any($top[];.id==$sample and .score!=$lp.token_logprobs[0])
 then error("invalid score for \($r.id)") else
 $p[0].letters[$r.answer] as $answer | $m[$i].token_ids[0] as $mux |
 {sample:($sample==$answer),first:($top[0].id==$answer),mux:($mux==$answer),
  tied:($top[0].score==$top[1].score),same:($mux==$top[0].id),changed:($sample!=$top[0].id)}
 end end] as $rows |
 {diagnostic:true,split:$control.split,panel_sha256:$control.panel_sha256,
  flare_probe_sha256:$raw,muxrt_sha256:$control.responses_sha256,total:384,
  sampled_correct:([$rows[]|select(.sample)]|length),raw_top1_correct:([$rows[]|select(.first)]|length),
  muxrt_correct:$control.overall.correct,top_score_ties:([$rows[]|select(.tied)]|length),
  sampled_differs_from_top1:([$rows[]|select(.changed)]|length),
  muxrt_same_as_top1:([$rows[]|select(.same)]|length),
  top1_only_correct:([$rows[]|select(.first and (.mux|not))]|length),
  muxrt_only_correct:([$rows[]|select(.mux and (.first|not))]|length)}
end'
