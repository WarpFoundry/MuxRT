#!/usr/bin/env bash
# Verify recorded responses against both the original score panel and
# the separate native pause/resume check. Arrival times are not replayed.
set -euo pipefail
n=${1:?size}
case "$n" in 0.8) row=7;; 2) row=8;; 4) row=9;; *) exit 2;; esac
[[ $# == 1 || $# == 2 ]] || exit 2
if [[ $# == 2 ]]; then
    dir=$(realpath -e "$2")
    live=true
else
    dir=$(mktemp -d)
    trap 'find "$dir" -depth -delete' EXIT
    live=false
fi
cd "$(dirname "$0")"
base=../hyperflare-bf16/resident-views/local$n.json
control=../native-resume/$row.json
worker=$(jq -er .worker_sha256 "$control")
if "$live"; then
  for kind in pt2 onnx direct; do
    cmp "$dir/pt2.live" "$dir/$kind.live"
    echo "$(sha256sum <"$dir/$kind.live"|cut -d' ' -f1)  $kind.live"
    test "$(sha256sum <"$dir/deploy-$kind/package/worker"|cut -d' ' -f1)" = "$worker"
  done
else
    gzip -dc "$n.jsonl.gz" >"$dir/pt2.live"
    digest=$(sha256sum <"$dir/pt2.live"|cut -d' ' -f1)
    printf "%s  %s.live\n" "$digest" pt2 "$digest" onnx "$digest" direct | cmp - "$n.sha256"
fi
jq -es --slurpfile ref "$base" '
  $ref[0] as $r |
  ([$r.first[]|[.ids,.token_logprobs]]+[$r.rows[]|[[.token],[.score]]]) as $base |
  length==848 and ($r.first|length)==30 and ($r.rows|length)==384 and
  (.[:828]|map([.ok.token_ids,.ok.token_logprobs]))==($base+($base|reverse))
' "$dir/pt2.live" >/dev/null
tail -20 "$dir/pt2.live" |
  jq -es --arg model "$(jq -er .model "$control")" --arg worker "$worker" --argjson scored true \
    -f ../../../benchmarks/decoder_panel/resume.jq | cmp - "$control"
