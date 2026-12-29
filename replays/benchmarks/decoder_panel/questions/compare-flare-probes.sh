#!/usr/bin/env bash
# Summarize changes relative to the same raw alternatives. This never
# turns the sampled probe into a matched greedy run.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected PANEL.json PROBE.jsonl CONTROL.jsonl CANDIDATE.jsonl' >&2;exit 2; }
here=$(dirname "$(realpath -e "$0")")
before=$(bash "$here/summarize-flare-probe.sh" "$1" "$2" "$3")
after=$(bash "$here/summarize-flare-probe.sh" "$1" "$2" "$4")
jq -ne --argjson a "$before" --argjson b "$after" --slurpfile panel "$1" --slurpfile f "$2" \
    --slurpfile old "$3" --slurpfile new "$4" '
    def count_if(test): [ .[] | select(test) ] | length;
    def changes: {
      both:count_if(.a and .b),
      lost:count_if(.a and (.b|not)),
      gained:count_if((.a|not) and .b),
      neither:count_if((.a or .b)|not)
    };
    if $a.panel_sha256!=$b.panel_sha256 or $a.flare_probe_sha256!=$b.flare_probe_sha256
      then error("different panel or reference") else . end |
    [range(384) as $i | $panel[0].rows[$i] as $row |
      $panel[0].letters[$row.answer] as $key |
      ($f[$i].response.choices[0].logprobs.top_logprobs[0] | to_entries |
       map({id:(.key|ltrimstr("token_id:")|tonumber),score:.value}) | sort_by(-.score,.id)) as $top |
      if ($top|map(.id)|unique|length)!=5 then error("duplicate token ID") else . end |
      $old[$i].token_ids[0] as $x | $new[$i].token_ids[0] as $y |
      {correct:($top[0].id==$key), tied:($top[0].score==$top[1].score),
       a:($x==$key),b:($y==$key),same:($x==$y),
       old_agrees:($x==$top[0].id),new_agrees:($y==$top[0].id)}] as $rows |
    {diagnostic:true,matched:false,control:$a,candidate:$b,
     all:($rows|changes),unchanged:($rows|count_if(.same)),
     reference_correct:($rows|map(select(.correct))|changes),
     unique_reference_correct:($rows|map(select(.correct and (.tied|not)))|changes),
     tied_reference_correct:($rows|map(select(.correct and .tied))|changes),
     agreement:($rows|map({a:.old_agrees,b:.new_agrees})|changes)} |
    if .reference_correct.neither+.reference_correct.gained!=$a.top1_only_correct or
       .reference_correct.neither+.reference_correct.lost!=$b.top1_only_correct or
       .agreement.both+.agreement.lost!=$a.muxrt_same_as_top1 or
       .agreement.both+.agreement.gained!=$b.muxrt_same_as_top1 or
       .all.both+.all.lost!=$a.muxrt_correct or .all.both+.all.gained!=$b.muxrt_correct
    then error("inconsistent transition totals") else . end'
