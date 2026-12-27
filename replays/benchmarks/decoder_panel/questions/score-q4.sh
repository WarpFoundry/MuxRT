#!/usr/bin/env bash
# One ordered raw-token result per JSONL line. Reject partial or mixed runs.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected PANEL.json FLARE.jsonl MUXRT.jsonl' >&2; exit 2; }
digest=$(sha256sum <"$1" | cut -d' ' -f1)
case "$digest" in
    1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775) split=development ;;
    ab3e4923a03042dbbf16e5277ff524b25309a1609759727f475ec18165a01dac) split=holdout ;;
    *) echo 'unknown Qwen4 panel' >&2; exit 2 ;;
esac
jq -ne --arg panel "$digest" --arg split "$split" --slurpfile p "$1" \
   --slurpfile f "$2" --slurpfile m "$3" '
  def token($row):
    if .id==$row.id and .input_ids==$row.tokens and
       (.token_ids|type=="array" and length==1) and (has("error")|not) and
       (.token_ids[0]|type=="number" and floor==. and .>=0 and .<248320)
    then .token_ids[0] else error("bad response for question \($row.id)") end;
  if ($f|length)!=384 or ($m|length)!=384 then error("expected 384 responses per engine") else
    [range(384) as $i | $p[0].rows[$i] as $row |
      ($f[$i]|token($row)) as $a | ($m[$i]|token($row)) as $b |
      $p[0].letters[$row.answer] as $key |
      {id:$row.id,subject:$row.subject,answer:$row.answer,expected:$key,
       flare:$a,muxrt:$b,flare_correct:($a==$key),muxrt_correct:($b==$key)}] as $rows |
    {panel_sha256:$panel,split:$split,total:384,
     flare_correct:([$rows[]|select(.flare_correct)]|length),
     muxrt_correct:([$rows[]|select(.muxrt_correct)]|length),
     lost:[$rows[]|select(.flare_correct and (.muxrt_correct|not))|.id],rows:$rows} |
    .pass=(.muxrt_correct>=.flare_correct and .lost==[])
  end'
