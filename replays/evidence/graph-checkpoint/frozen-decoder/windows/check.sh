#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq -es '
  .[0:3] as $reports | .[3].full_mismatches as $miss |
  $reports[0].runs as $full | ($reports[1].runs + $reports[2].runs) as $decoded |
  ($reports|map([.program_sha256,.weights_sha256,.config_sha256])|unique|length)==1 and
  all($reports[]; .allow_bf16_reduced_precision_reduction==true) and
  ($full|map(.rows)|sort)==[5,133,259,514,515] and
  ($decoded|map(.rows)|sort)==[5,133,259,514,515] and
  all($full[]; . as $f | ($decoded[]|select(.rows==$f.rows)) as $r |
      ($r.segments|add)==$r.rows and ($f.segments|add)==$f.rows and
      ($r.selected|length)==(if $r.rows==133 then 6 else 3 end) and
      $f.selected==[$r.selected[-1]] and $f.suffixes==$r.suffixes and
      ($f.residual_sha256|length)==7 and $r.residual_sha256==$f.residual_sha256 and
      $f.logits_sha256==$r.logits_sha256) and
  ([$full[]|select(.suffixes[0].token!=.selected[0])|[.suffixes[0].token,.selected[0]]]|sort)
    ==($miss|map([.expected,.full])|sort)
' 1.json 3.json 6.json ../comparison.json
