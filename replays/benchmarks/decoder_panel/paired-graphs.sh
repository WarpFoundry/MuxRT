#!/usr/bin/env bash
# Recompute both verdicts from raw traces. A failed comparison still emits the report.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected PROMPTS LABELS PT2_DIR ONNX_DIR' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for dir in "$3" "$4"; do
    "$here/paired.sh" "$1" "$2" "$dir"/{first,repeat,quality}.json >>"$work/reports" || {
        code=$?
        if [[ $code != 1 ]]; then exit "$code"; fi
    }
done
report=$(jq -es '
    def check($ok; $why): if $ok then . else error($why) end;
    def ids: [.samples[]|[.local.ids,.peer.ids]];
    def device($a):
        .source_sha256==$a.panel_sha256 and (.samples|length)==30 and
        all(.samples|to_entries[]; $a.samples[.key] as $r | .key as $i | .value |
          .case==$i and .length==$r.length and .warmup==$r.warmup and
          .id==$r.local.ids[0] and (.stream_ns|type=="number" and .>0 and .==floor));
    def medians: .samples[6:]|group_by(.length)|map({tokens:.[0].length,
        ms:(map(.stream_ns)|sort|(.[3]+.[4])/2000000)});
    . as [$p,$o,$a,$b,$q,$u,$c,$d,$r,$v]
    | check(length==10; "missing or extra record")
    | check(([$a,$b,$c,$d]|unique|length)==4; "timing run reused")
    | check(($a|ids)==($c|ids) and $q==$r; "graph sources disagree")
    | check(($u|device($a)) and ($v|device($c)); "unmatched device intervals")
    | {pt2:($p+{device_ms:($u|medians)}),onnx:($o+{device_ms:($v|medians)}),
       timing_ok:($p.timing_ok and $o.timing_ok),quality_ok:($p.quality_ok and $o.quality_ok)}
' "$work/reports" "$3"/{first,repeat,quality,device}.json "$4"/{first,repeat,quality,device}.json)
printf '%s\n' "$report"
jq -e '.timing_ok and .quality_ok' <<<"$report" >/dev/null
