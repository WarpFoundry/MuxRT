#!/usr/bin/env bash
# Report one complete MuxRT run without substituting it for a comparison.
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected PANEL.json MUXRT.jsonl' >&2; exit 2; }
digest=$(sha256sum <"$1"|cut -d' ' -f1)
case "$digest" in
    1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775) split=development ;;
    ab3e4923a03042dbbf16e5277ff524b25309a1609759727f475ec18165a01dac) split=holdout ;;
    *) echo 'unknown Qwen4 panel' >&2; exit 2 ;;
esac
jq -ne --arg panel "$digest" --arg split "$split" --slurpfile p "$1" \
   --arg raw "$(sha256sum <"$2"|cut -d" " -f1)" --slurpfile m "$2" '
  if ($m|length)!=384 then error("expected 384 responses") else
    [range(384) as $i | $p[0].rows[$i] as $r | $m[$i] |
      if .id!=$r.id or .input_ids!=$r.tokens or has("error") or
         (.token_ids|type!="array" or length!=1) or
         (.token_ids[0]|type!="number" or floor!=. or .<0 or .>=248320)
      then error("bad response for question \($r.id)") else
        .token_ids[0] as $id |
        [range($r.choices) | $p[0].letters[([65+.]|implode)]] as $choices |
        {subject:$r.subject,correct:($id==$p[0].letters[$r.answer]),
         invalid:($choices|index($id)==null)}
      end] as $rows |
    def counts: {total:length,correct:map(select(.correct))|length,
                 outside_choices:map(select(.invalid))|length};
    {engine:"muxrt",split:$split,panel_sha256:$panel,responses_sha256:$raw,
     overall:($rows|counts),subjects:($rows|group_by(.subject)|map({subject:.[0].subject}+counts))}
  end'
