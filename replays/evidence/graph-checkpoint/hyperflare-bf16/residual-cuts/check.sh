#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
(cd .. && sha256sum -c history/history.sha256 >/dev/null)
test "$(sha256sum <../graphs/reloaded.json | cut -d' ' -f1)" = "$(jq -r .reference_sha256 audit.json)"
mapfile -t history < <(awk '{print "../" $2}' ../history/history.sha256)
jq -es --slurpfile audit audit.json --slurpfile cuts cuts.json --slurpfile report plans.json '
  .[0].samples as $src | .[1].samples as $pair | .[6:] as $hist |
  $audit[0] as $a | $a.policies.allowed.tokens as $x | $a.policies.disabled.tokens as $y |
  $report[0].retention as $r |
  [range(384) as $i | $pair[$i] as $p | $p.answer as $g |
    if $src[$i].id!=$p.id then error("question order") else
    {id:$p.id, a:($x[$i]==$g), b:($y[$i]==$g), change:($x[$i]!=$y[$i]),
     required:($x[$i]==$g or $p.peer==$g or any($hist[]; .samples[$i].peer==$g))} end] as $rows |
  ($hist|length)==36 and ($pair|length)==384 and ($y|length)==384 and
  ($src|map(.token))==$x and $a.panel_sha256==$r.panel_sha256 and
  ($rows|map(select(.change))|length)==$a.changed and
  ($rows|map(select(.a and (.b|not)).id))==$a.lost and
  ($rows|map(select(.b and (.a|not)).id))==$a.gained and
  ($rows|map(select(.a))|length)==$a.policies.allowed.correct and
  ($rows|map(select(.b))|length)==$a.policies.disabled.correct and
  ($rows|map(select(.required))|length)==$r.required and
  ($cuts[0][1].program_sha256==$a.program_sha256 and $cuts[0][2].program_sha256==$a.program_sha256) and
  all(range(3); . as $i | $cuts[0][1].runs[$i] as $l | $cuts[0][2].runs[$i] as $h |
      $l.trace_sha256==$h.trace_sha256 and $l.selected==$h.selected and
      (($pair|map(.id)|index([11275,7324,7677][$i])) as $j |
      $h.cuts[0]==$x[$j] and $l.cuts[0]==$y[$j] and $l.selected==$pair[$j].local)) and
  (. as $all | all(range(4); . as $k |
    $all[$k+2] as $q | $r.candidates[["standard","branches","permitted","combined"][$k]] as $v |
    $q.panel_sha256==$a.panel_sha256 and ($q.answers|map(.id))==($pair|map(.id)) and
    ([range(384) as $i|select($q.answers[$i].token==$pair[$i].answer)]|length)==$v.correct and
    ([range(384) as $i|select($rows[$i].required and $q.answers[$i].token!=$pair[$i].answer)|$pair[$i].id]|sort)==$v.lost))
' ../graphs/reloaded.json ../history/paired/pt2/quality.json standard.json branches.json permitted.json combined.json "${history[@]}"
