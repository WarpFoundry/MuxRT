#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rows(){ jq -R 'split(" ")|map(tonumber)' activity.txt; }
rows|jq -es -f ../matrix-prefill/activity.jq |cmp - activity.json
rows|jq -es --slurpfile reference ../gb206-replay/device/prefill.json -f budget.jq |cmp - budget.json
if rows|jq -s '.[8][9]+=1'|jq -e --slurpfile reference ../gb206-replay/device/prefill.json -f budget.jq >/dev/null 2>&1;then exit 1;fi
gzip -dc ../matrix-prefill/control-speed.jsonl.gz|jq -c '[.token_ids,.logits]'|sha256sum |cmp - trace.sha256
{ cat ../matrix-prefill/speed.sha256;tail -1 ../pinned-preload/inputs.sha256
  sed -n 's/  pin.json$/  plugin.json/p' ../pinned-preload/inputs.sha256; } |cmp - inputs.sha256
for run in lean1 warp1 base1;do
    cmp "$run.sha" ../expert-retention/base.sha
    gzip -dc "$run.log.gz" |grep -Fx 'Host pinned 6936330240 total 6936330240' >/dev/null
    gzip -dc "$run.log.gz" |awk '/ at /{print $4}'|jq -sc -f ../warp-projections/timing.jq|cmp - "$run.json"
done
