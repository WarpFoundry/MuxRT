#!/usr/bin/env bash
set -euo pipefail
panel=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$0")"
test "$(sha256sum "$panel"|cut -d' ' -f1)" = "$(jq -r .panel_sha256 ../attention-slices/paired/pt2/quality.json)"
for tag in base aligned window stable; do
    gzip -dc "$tag.jsonl.gz" | jq -sc --slurpfile panel "$panel" -f ../grants/check.jq
done
gzip -dc stable.jsonl.gz | jq -es --slurpfile panel "$panel" --slurpfile q ../attention-slices/paired/pt2/quality.json '
    [$panel[0].rows[] | .id, (if (.tokens|length)>256 then .id else empty end),
      (if (.tokens|length)>127 then .id else empty end)] as $ids |
    length==2*($ids|length) and .==reverse and
    ([to_entries[:($ids|length)][] | {id:$ids[.key],v:.value.ok}] |
     group_by(.id) | all(.[]; (map(.v)|unique|length)==1) and
     map([.[0].id,.[0].v.token_ids])==([$q[0].samples[]|[.id,[.local]]]|sort))'
jq -e '.requests==175 and .changed==[] and .scores==[]' after.json
