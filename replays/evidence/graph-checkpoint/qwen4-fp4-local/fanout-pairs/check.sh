#!/usr/bin/env bash
set -euo pipefail
client=$(realpath -e "${1:?path to q4-speed}")
cd "$(dirname "$0")"
data=${2:-data}
bash ../gb206-replay/check-speed.sh "$client" "$data"
bash activity.sh "$data/device" |cmp - "$data/activity.tsv"
bash routes.sh "$data/device" |cmp - "$data/routes.tsv"
jq -e --slurpfile model ../gb206-replay/model.json '
    .root==$model[0].root and .max_model_len==2048 and .flare==$model[0].flare
' "$data/model.json" >/dev/null
for mode in pairs device;do
    dir="$data/$mode"
    gzip -dc "$dir/resources.gz" |jq -es --slurpfile rows <(gzip -dc "$dir/jsonl.gz") -f resource-windows.jq |cmp - "$dir/windows.json"
    test "$(grep -c 'Verify core.*3 signatures' "$dir/startup.txt")" = 5
    test "$(grep -c 'Shut down server' "$dir/startup.txt")" = 5
    gzip -dc "$dir/jsonl.gz" |jq -c 'select(.engine=="muxrt")|[.round,.sample,.prompt,.result.ids,.result.token_logprobs]' |
        cmp - <(gzip -dc ../matrix-fanout/service.jsonl.gz |jq -c '[.round,.sample,.prompt,.result.ids,.result.token_logprobs]')
    jq -ce '.buckets[] | [.prompt_tokens,.ttft.latency_ratio,.decode_15.throughput.ratio]' "$dir/report.json"
done
jq -ce '.device_prefill.buckets[]|[.prompt_tokens,.latency_ratio]' "$data/device/prefill.json"
