#!/usr/bin/env bash
# Validate the second panel independently of historical development scores.
set -euo pipefail
[[ $# == 4 || $# == 6 ]] || { echo 'expected PROMPTS DEVELOPMENT HOLDOUT SOURCE [PAIRED_DIR HOLDOUT_DIR]' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
sha() { sha256sum <"$1" | cut -d' ' -f1; }
development=$(sha "$2")
holdout=$(sha "$3")
manifest=$(jq -er '.local_source_sha256 | to_entries[] | "\(.value)  \(.key)"' "$1" | sha256sum | cut -d' ' -f1)
jq -es --arg dev "$development" --arg held "$holdout" --arg model "$manifest" '
    def nat: type=="number" and isfinite and floor==. and .>=0;
    def valid:
        (.rows|type=="array" and length==384) and
        all(.rows[]; (.id|nat) and (.tokens|type=="array" and length>0 and length<1024 and all(.[];nat)));
    . as [$p,$a,$b,$s] |
    length==4 and ($a|valid) and ($b|valid) and
    ($a.data|type=="string" and length>0) and $a.data==$b.data and
    $a.tokenizer==$b.tokenizer and $b.tokenizer==$p.local_source_sha256["tokenizer.json"] and
    $s.tokenizer==$b.tokenizer and $s.checkpoint_sha256==$model and $s.panel_sha256==$held and
    ($s.disjoint_from_sha256|type=="array" and index($dev)!=null) and
    ([$a.rows[], $b.rows[]] | (map(.id)|unique|length)==768 and (map(.tokens)|unique|length)==768) and
    ($s.samples|length)==384 and all(range(384); . as $i |
        $s.samples[$i] as $r | $b.rows[$i] as $q |
        $r.id==$q.id and ($r.token|nat) and ($r.answer|nat) and $r.answer==$b.letters[$q.answer])
' "$1" "$2" "$3" "$4" >/dev/null
[[ $# == 6 ]] || exit 0
for name in sha256.txt weights.json capacity.json; do cmp "$5/$name" "$6/$name"; done
for kind in pt2 onnx; do
    cmp "$5/pt2/peer.identity" "$5/$kind/peer.identity"
    cmp "$5/pt2/peer.identity" "$6/$kind/peer.identity"
done
jq -es '
    . as $runs | length==8 and all(.[]; (.samples|length)==30) and
    all("local","peer"; . as $side |
        ($runs | map([.samples[][$side].arrival_ns]) | unique | length)==8)
' "$5"/{pt2,onnx}/{first,repeat}.json "$6"/{pt2,onnx}/{first,repeat}.json >/dev/null
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
rc=0
bash "$here/paired-graphs.sh" --report-peer-drift --require-reverse "$1" "$3" \
    "$6/pt2" "$6/onnx" "$4" >"$work/report" || rc=$?
[[ $rc -le 1 && -s $work/report ]]
cmp "$work/report" "$6/report.json"
jq -e --argjson status "$rc" '
    (.quality_ok|type=="boolean") and (.timing_ok|type=="boolean") and
    ($status==(if .quality_ok and .timing_ok then 0 else 1 end))
' "$work/report" >/dev/null
