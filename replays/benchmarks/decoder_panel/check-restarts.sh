#!/usr/bin/env bash
# Compare independent captures of the same engine and panel, including
# changes that repeat exactly within each process but differ after restart.
set -euo pipefail
[[ $# -ge 2 ]] || { echo 'expected RUN1.json RUN2.json [RUN3.json ...]' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
for run in "$@"; do
    jq -se 'length==1' "$run" >/dev/null || exit 2
    jq -se --argjson report_drift true -f "$here/validate-sequential.jq" "$1" "$run" >/dev/null || exit 2
done
report=$(jq -se '
    def panel_key: [.timing_sha,.quality_sha,.tokenizer,[.rows[]|[.id,.answer]]];
    if (map(panel_key)|unique|length)!=1 or
       (.[0]|[.timing_sha,.quality_sha,.tokenizer]|any(.[]; type!="string" or (test("^[a-f0-9]{64}$")|not)))
    then error("different or missing inputs") else . end |
    def changes: unique|length>1;
    {runs:length,
     within:[.[]|[.rows[]|select(.score!=.reverse_score)|.id]],
     question_ids:[range(384) as $i|map(.rows[$i])|
         select([.[]|.token,.reverse]|changes)|.[0].id],
     question_scores:[range(384) as $i|map(.rows[$i])|
         select([.[]|.score,.reverse_score]|changes)|.[0].id],
     timing_ids:[range(30) as $i|select([.[]|(.first,.repeat)[$i].ids]|changes)|$i],
     timing_scores:[range(30) as $i|select([.[]|(.first,.repeat)[$i].token_logprobs]|changes)|$i]}
    | .pass=([.question_ids,.question_scores,.timing_ids,.timing_scores]|all(.[];length==0))
' "$@") || exit 2
printf '%s\n' "$report"
jq -e '.pass' <<<"$report" >/dev/null
