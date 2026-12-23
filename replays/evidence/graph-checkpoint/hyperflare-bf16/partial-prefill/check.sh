#!/usr/bin/env bash
set -euo pipefail
archives=${1:+$(realpath -e "$1")}
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
cp ../../../../benchmarks/decoder_panel/loopback.go "$tmp/"
patch -s -o "$tmp/solo.go" "$tmp/loopback.go" <../direct-2b-4b/solo.patch
patch -s -o "$tmp/tails.go" "$tmp/solo.go" <client.patch
grep -E '  (solo|tails)\.go$' binaries.sha256 | (cd "$tmp"; sha256sum -c --quiet -)
for n in 0.8 2 4; do
    gzip -dc "$n.json.gz" | jq -ce --arg n "$n" '
      def valid:
        length==160 and all(to_entries[];
          .value.length==(128+(.key/10|floor)) and .value.warmup==(.key%10<2) and
          (.value.response | (.ids|length)==1 and (.token_logprobs|length)==1 and
           (.arrival_ns|length)==1 and (.arrival_ns[0]|type=="number" and .>0)));
      def times:
        map(select(.warmup|not)) | group_by(.length) |
        map(map(.response.arrival_ns[0]) | sort | (.[3]+.[4])/2000000);
      if length!=6 or (all(.[];valid)|not) or
         (map(map(del(.response.arrival_ns)))|unique|length)!=1
      then error("invalid timing or changed response")
      else map(times) | {size:$n,stock:.[0:2],rejected:.[2:4],grouped:.[4:6]} end'
done
if [[ -n $archives ]]; then
    manifest=$PWD/archives.sha256
    (cd "$archives"; sha256sum -c --quiet "$manifest")
fi
for n in 0.8 2 4; do
    bash ../../import-replay/verify.sh "$n"
    gzip -dc "../../import-replay/$n.jsonl.gz" | sha256sum | sed "s/  -$/  $n.check/" | grep -Fxf - direct.sha256 >/dev/null
done
jq -e 'map(.size)==["0.8","2","4"] and
       all(.[]; .fragments=={requests:16,changed:[]} and
           .windows=={requests:175,changed:[],scores:[]})' partitions.json >/dev/null
