#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:?device archive}
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
printf 'engine\tround\ttokens\tprompt_groups\tlast_group\tdecode_groups\n'
for i in {0..9}; do
    xzcat "$dir/0$i.tsv.xz" |
        awk '$5~/wave|rank_rows|reduce_routes|tiered_moe_gather_kernel|W4A16|A4Packed/ || ($5=="@copy" && $4==2)' |
        sort -T "$tmp" -S 16M -k1,1n >"$tmp/events"
    jq -er --argjson i "$i" '.samples[$i*3:($i+1)*3] | if length!=3 then error("samples") else .[] end |
        [.engine,.round,.prompt_tokens,.device.first_activity_ns,.device.first_output_ns,
        (.device.first_output_ns+.device.decode_span_ns),.device.output_copy_bytes]|@tsv' "$dir/prefill.json" |
    while read -r engine round n a b c size; do
        awk -v engine="$engine" -v round="$round" -v n="$n" -v start="$a" -v first="$b" -v end="$c" \
            -v size="$size" -f "$here/routes.awk" "$tmp/events"
    done
done
