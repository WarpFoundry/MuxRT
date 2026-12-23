#!/usr/bin/env bash
# Recompute both verdicts from raw traces. A failed comparison still emits the report.
set -euo pipefail
diagnose=false
reverse=()
if [[ ${1:-} == --report-peer-drift ]]; then diagnose=true; shift; fi
if [[ ${1:-} == --require-reverse ]]; then reverse=(--require-reverse); shift; fi
[[ $# == 5 ]] || { echo 'expected [--report-peer-drift] [--require-reverse] PROMPTS LABELS PT2_DIR ONNX_DIR SOURCE' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for dir in "$3" "$4"; do
    "$here/paired.sh" "${reverse[@]}" "$1" "$2" "$dir"/{first,repeat,quality}.json >>"$work/reports" || {
        code=$?
        if [[ $code != 1 ]]; then exit "$code"; fi
    }
done
report=$(jq -es --argjson diagnose "$diagnose" --slurpfile source "$5" '
    def check($ok; $why): if $ok then . else error($why) end;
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
    | check([$a.samples[].local.ids]==[$c.samples[].local.ids]; "graph sources disagree on local generation")
    | check([$a.samples[].peer.ids]==[$c.samples[].peer.ids]; "graph sources disagree on peer generation")
    | (if ($p|has("score_drift")) then
        def changed($side): [$a.samples[] | .case as $i |
            select(.[$side].token_logprobs!=$c.samples[$i][$side].token_logprobs) | $i];
        {cross_timing_drift:{local:changed("local"),peer:changed("peer")}}
       else {} end) as $cross
    | ([$q.samples,$r.samples]|transpose|map(select(.[0].peer_logprob!=.[1].peer_logprob or
        .[0].reverse.peer_logprob!=.[1].reverse.peer_logprob)|.[0].id)) as $drift
    | ($diagnose and ($drift|length)>0 and
        ($q|del(.samples[].peer_logprob, .samples[].reverse.peer_logprob))==($r|del(.samples[].peer_logprob, .samples[].reverse.peer_logprob))) as $peer_only
    | if $q!=$r and ($peer_only|not) then
        ([$q.samples,$r.samples]|transpose|map(select(.[0]!=.[1]))|first) as $pair
        | if $pair==null then error("graph sources disagree on quality metadata")
          else (["local","local_logprob","peer","peer_logprob","peer_tie","reverse"]|
              map(. as $key | select($pair[0][$key]!=$pair[1][$key]))) as $fields
          | error("graph sources disagree on question \($pair[0].id) fields \($fields|join(","))")
          end
      else . end
    | check(($u|device($a)) and ($v|device($c)); "unmatched device intervals")
    | check(($source|length)==1 and ($source[0].samples|length)==384 and
        $source[0].panel_sha256==$q.panel_sha256; "wrong source panel")
    | ([$q.samples,$source[0].samples]|transpose
    | check(all(.[]; .[0].id==.[1].id and (.[1].token|type=="number" and floor==. and .>=0));
            "source prediction missing or misaligned")
    | {correct:map(select(.[1].token==.[0].answer))|length,
       matches:map(select(.[1].token==.[0].local))|length,
       lost:map(select(.[1].token==.[0].answer and .[0].local!=.[0].answer)|.[0].id),
       peer_only_correct:map(select(.[1].token!=.[0].answer and .[0].peer==.[0].answer)|.[0].id),
       required_correct:map(select(.[1].token==.[0].answer or .[0].peer==.[0].answer))|length}) as $original
    | {original:$original,pt2:($p+{device_ms:($u|medians)}),onnx:($o+{device_ms:($v|medians)}),
       timing_ok:($p.timing_ok and $o.timing_ok),peer_score_drift:$drift,quality_ok:($drift==[] and $original.lost==[] and $p.quality_ok and $o.quality_ok)}
    | . + $cross
    | if has("cross_timing_drift") then .quality_ok = (.quality_ok and all(.cross_timing_drift[];length==0)) else . end
' "$work/reports" "$3"/{first,repeat,quality,device}.json "$4"/{first,repeat,quality,device}.json)
printf '%s\n' "$report"
jq -e '.timing_ok and .quality_ok' <<<"$report" >/dev/null
