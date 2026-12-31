#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:-"$here/data/device"}
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
printf 'engine\tround\ttokens\tphase\tspan_ns\tkernel_union_ns\tother_busy_ns\tidle_ns\th2d_bytes\th2d_sum_ns\tkernels\tflare_wait_sum_ns\n'
for i in {0..9};do
    jq -er --argjson i "$i" '.samples[$i*3:($i+1)*3][] |
        [.engine,.round,.prompt_tokens,.device.first_activity_ns,.device.first_output_ns,
        .device.decode_span_ns,.device.busy_ns]|@tsv' "$dir/prefill.json" >"$tmp/windows"
    xzcat "$dir/0$i.tsv.xz" |sort -T "$tmp" -S 32M -k1,1n |awk -f "$here/activity.awk" "$tmp/windows" -
done
