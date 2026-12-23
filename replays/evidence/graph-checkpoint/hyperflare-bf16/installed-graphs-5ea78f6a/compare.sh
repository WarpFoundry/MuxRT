#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for n in 2 4; do
    for kind in pt2 onnx; do
        file=$tmp/$kind.json
        gzip -dc "$n/$kind.json.gz" >"$file"
        test "$(sha256sum <"$file" | cut -d' ' -f1)" = "$(jq -er ".captures.$kind" "$n/build.json")"
        jq -s -f ../direct-2b-4b/solo.jq "$file" "../rebuilt-cores/$n/peer$n.json" >"$tmp/$n-$kind.json"
    done
    bash ../../../../benchmarks/decoder_panel/check-restarts.sh "$tmp/pt2.json" "$tmp/onnx.json" | diff - "$n/repeat.json"
done
jq -s '
  def service:
    if (.local.drift!=[] or .peer.drift!=[] or .local.forward!=.local.reverse or .peer.forward!=.peer.reverse) then error("answer drift") else . end |
    . as $x | {quality:{local:.local.forward,peer:.peer.forward,lost:.lost},
      runs:[range(2) as $i | [range(3) as $j |
        {tokens:$x.local.timings[$i][$j].tokens,
         local:$x.local.timings[$i][$j],peer:$x.peer.timings[$i][$j]}]]};
  def summarize:
    if (map(.quality|{local,peer,lost})|unique|length)!=1 then error("quality mismatch") else . end |
    .[0].quality as $q | [.[].runs[][]] as $r |
    if ($r|map(.tokens)|sort)!=([range(4)|16,128,512]|sort) then error("incomplete timings") else . end |
    {local:$q.local,peer:$q.peer,lost:$q.lost,
     passed:([$r[] | (.local.first_ms<=.peer.first_ms),(.local.decode15_ms<=.peer.decode15_ms)|select(.)]|length),
     timings:($r|group_by(.tokens)|map(
       def span: [min,max];
       def engine: {first_ms:(map(.first_ms)|span),next15_ms:(map(.decode15_ms)|span),
                    tokens_s:(map(15000/.decode15_ms)|span)};
       {tokens:.[0].tokens,peer:(map(.peer)|engine),local:(map(.local)|engine),
        gain_pct:(map(100*(.peer.decode15_ms/.local.decode15_ms-1))|span)}))};
  {"0.8B":([.[0].pt2,.[0].onnx]|summarize),
   "2B":(.[1:3]|map(service)|summarize),
   "4B":(.[3:5]|map(service)|summarize)}
' ../installed-5ea78f6a/bundle/paired/report.json "$tmp"/{2,4}-{pt2,onnx}.json
