#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
d=$(mktemp -d)
trap 'find "$d" -depth -delete' EXIT
cp timing.json.gz ind-stats.json "$d/"
expected=$(awk '$2=="independent.json"{print $1}' inputs.sha256)
cd "$d"
jq -nc '[range(1;7) as $i | range(1;33) as $k | [($k*16),($k*16-1)][] as $n| {id:("\($i)-\($n)"),length:$n,tokens:[range($n) as $pos | ((($i*104729+$n*1009+$pos*8191+($pos*$pos*31))%64000)+1024)]}]' >"$d/independent.json"
test "$(sha256sum independent.json | cut -d" " -f1)" = "$expected"
gzip -dc timing.json.gz >samples.json
i=0
for part in installed1 regular1 trial1 trial2 regular2 installed2; do
    jq --argjson i "$i" 'map({token:.token[$i], ns:.ns[$i]})' samples.json >"$part.json"
    i=$((i+1))
done
mv ind-stats.json expected.json
jq -s '
def med: sort | length as $n| (.[($n/2|floor)]+.[(($n-1)/2|floor)])/2000000;
.[0] as $q | .[1:] as $x |
if any($x[];length!=($q|length)) then error("count") else . end |
[range($q|length) as $i|{length:$q[$i].length,tokens:[$x[]|.[$i].token],ns:[$x[]|.[$i].ns]}] |
def summary: . as $a|{n:length,ms:[range(6) as $j|[$a[].ns[$j]]|med],changed:([.[]|select(.tokens[0]!=.tokens[2])]|length),unstable:([.[]|select(.tokens[0]!=.tokens[5] or .tokens[1]!=.tokens[4] or .tokens[2]!=.tokens[3])]|length)};
{total:summary,by_shape:(group_by([(((.length-1)/64)|floor),.length%16])|map({min:map(.length)|min,max:map(.length)|max}+summary))}' independent.json installed1.json regular1.json trial1.json trial2.json regular2.json installed2.json >ind-stats.json
cmp expected.json ind-stats.json
