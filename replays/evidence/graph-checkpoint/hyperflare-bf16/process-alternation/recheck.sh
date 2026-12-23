#!/usr/bin/env bash
set -euo pipefail
q=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
b=../../../../benchmarks/decoder_panel
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
rc=0
bash "$b/check-alternating.sh" live >"$work/comparison" || rc=$?
[[ $rc == 1 ]]
cmp "$work/comparison" live/comparison.json
cmp live/weights.json paired/weights.json
cmp paired/weights.json ../paired-reverse/paired/weights.json
cmp live/pt2/peer.identity paired/pt2/peer.identity
cmp live/onnx/peer.identity paired/onnx/peer.identity
rc=0
bash "$b/paired-graphs.sh" --report-peer-drift --require-reverse ../../hyperflare-baseline/samples.json \
    "$q" paired/pt2 paired/onnx ../greedy/source.json >"$work/report" || rc=$?
[[ $rc -le 1 ]]
cmp "$work/report" paired/report.json
(cd .. && sha256sum -c --quiet paired-reverse/history.sha256)
mapfile -t prior < <(sed 's@^.*  @../@' ../paired-reverse/history.sha256)
prior+=(../paired-reverse/paired/{pt2,onnx}/quality.json)
[[ ${#prior[@]} == 91 ]]
for k in pt2 onnx; do
    jq -r --arg k "$k" '.checkpoints[$k]|to_entries[]|"\(.value)  \($k)/\(.key)"' live/build.json >"$work/files"
    grep -Fxf "$work/files" paired/sha256.txt | cmp - "$work/files"
    grep -Fxq "$(awk -v f="$k-worker" '$2==f{print $1}' live/tools.sha256)  $k/worker" paired/sha256.txt
    grep -Fxq "$(awk '$2=="host"{print $1}' live/tools.sha256)  host" paired/sha256.txt
    jq -es '.[0] as $a | .[1] as $b |
        [$a.rows[]|[.id,.answer,.token,.score,.reverse,.reverse_score]]==
        [$b.samples[]|[.id,.answer,.local,.local_logprob,.reverse.local,.reverse.local_logprob]]' \
        "live/$k.json" "paired/$k/quality.json" >/dev/null
    jq -e '.interval_ms==10 and .worker_mib==2256 and .peer_mib==1658 and .worker_samples>0 and .peer_samples>0' "paired/$k/residency.json" >/dev/null
    bash "$b/archive-quality.sh" "$q" ../greedy/source.json "paired/$k/quality.json" "${prior[@]}" >"$work/current"
    cmp "$work/current" retention.json
done
