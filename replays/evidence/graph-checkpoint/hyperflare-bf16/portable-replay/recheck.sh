#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
head -3 ../installed-trial/graphs.sha256 | cmp - export.sha256
jq -es --arg digest "$(awk '$2=="exports/decoder.pt2"{print $1}' export.sha256)" '
  length==3 and (.[0]|del(.source_replay.transformers))==(.[1]|del(.source_replay.transformers)) and
  .[1].source_replay.transformers==null and .[1].source_replay.changed==[] and
  (.[2].source_replay.changed|length)==25 and
  (map(.source_replay|[.operators_sha256,.reference_sha256,.panel_sha256])|unique|length)==1 and
  all(.[]; .source_replay.program_sha256==$digest and .source_replay.total==384 and .ready_for_timing==[])
' modern.json standalone.json legacy.json
jq -es '.[0].full_mismatches==[] and .[0].matching_prefix==88 and
    (.[1].full_mismatches|length)==2 and .[1].matching_prefix==346 and
    all(.[]; .state_mismatches==[])' math-fixture.json math-extra.json
jq -es 'map(.requests)==[66,264] and all(.[];.changed==[])' math-fixture-windows.json math-extra-windows.json
jq -es --slurpfile j joint.json --slurpfile src ../graphs/reloaded.json '
  .[0].answers as $base |
  (["aligned","ordered","mapped","math"] as $names | all(to_entries[];
    $names[.key] as $key | .value.answers as $a |
    ($a|map(.id))==($base|map(.id)) and
    ($a|map(select(.correct))|length)==$j[0].retention.candidates[$key].correct and
    ([$base,$a]|transpose|map(select(.[0].correct and (.[1].correct|not))|.[0].id))==$j[0].local_changes[$key].lost
  )) and
  ([.[3].answers,$src[0].samples]|transpose|map(select(.[0].token==.[1].token))|length)==366 and
  $j[0].ready_for_timing==[]
' ../aligned-service/aligned/quality.json ordered.json mapped.json math.json
