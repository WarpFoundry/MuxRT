#!/usr/bin/env bash
# Compare two runs of MuxRT without assigning either run to Flare.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected PANEL.json CONTROL.jsonl CANDIDATE.jsonl' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
control=$(bash "$here/summarize-q4.sh" "$1" "$2")
candidate=$(bash "$here/summarize-q4.sh" "$1" "$3")
jq -ne --argjson a "$control" --argjson b "$candidate" --slurpfile panel "$1" \
    --slurpfile before "$2" --slurpfile after "$3" '
    [range(384) as $i | $panel[0].rows[$i] as $row |
      $panel[0].letters[$row.answer] as $key |
      $before[$i].token_ids[0] as $x | $after[$i].token_ids[0] as $y |
      {same:($x==$y),before:($x==$key),after:($y==$key)}] as $rows |
    {engine:"muxrt",split:$a.split,panel_sha256:$a.panel_sha256,
     control:($a|{responses_sha256,overall}),candidate:($b|{responses_sha256,overall}),
     unchanged:([$rows[]|select(.same)]|length),
     lost:([$rows[]|select(.before and (.after|not))]|length),
     gained:([$rows[]|select(.after and (.before|not))]|length),
     changed_incorrect:([$rows[]|select((.before or .after or .same)|not)]|length)} |
    if .unchanged+.lost+.gained+.changed_incorrect!=384 or
       .control.overall.correct-.lost+.gained!=.candidate.overall.correct
    then error("transition totals do not match") else . end'
