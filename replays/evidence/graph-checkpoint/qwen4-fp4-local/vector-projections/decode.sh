#!/usr/bin/env bash
# Compare kernel duration sums between first and last logits downloads.
set -euo pipefail
export LC_ALL=C
[[ $# == 2 ]] || { echo 'expected DEVICE.json WORKER.tsv.zst' >&2; exit 2; }
jq -er '
  if map(.prompt_tokens) != [16,128,512] then error("unexpected panel") else .[] end |
  [.prompt_tokens,.device.first_output_ns,
   (.device.first_output_ns+.device.decode_span_ns)] | @tsv' "$1" |
while read -r tokens start end; do
    zstd -dc "$2" | awk -F'\t' -v lo="$start" -v hi="$end" -v tokens="$tokens" '
      $1<lo || $2>hi {next}
      $5=="@copy" && $4==2 && $3==993280 {outputs++; if ($2==hi) final++}
      $5 ~ /^@/ {next}
      {
        group="other"
        if ($5 ~ /project_wave/) group="routed"
        else if ($5 ~ /tile_dot|matvec/) {
          if ($5 ~ /EncodingE0E/) group="bf16"
          else if ($5 ~ /EncodingE1E/) group="routed"
          else if ($5 ~ /EncodingE2E/) group="mx"
          else exit 1
        } else if ($5 ~ /9attentionI/) group="attention"
        sum[group]+=$2-$1
        count[group]++
      }
      END {
        if (outputs!=15 || final!=1) exit 1
        for (i in sum) printf "%d\t%s\t%d\t%.0f\n",tokens,i,count[i],sum[i]
      }' | sort -k2,2
done
