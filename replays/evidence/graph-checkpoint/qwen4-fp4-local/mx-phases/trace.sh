#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
for capture in gb206-replay scattered-reads; do
    dir="../$capture/device"
    jq -er '.samples|to_entries[]|select(.value.engine=="local-flare")|
        [(.key/3|floor),.value.round,.value.prompt_tokens,.value.device.first_activity_ns,
         .value.device.first_output_ns,.value.device.decode_span_ns]|@tsv' "$dir/prefill.json" |
    while read -r file round n start first decode; do
        printf -v file "%02d" "$file"
        xzcat "$dir/$file.tsv.xz" |
        awk -v a="$start" -v b="$first" -v span="$decode" -v n="$n" -v r="$round" -v dir="$capture" '
            $1>=a && $2<=b+span {
                p=($1>=b)
                if ($5~/MXFP8MultiRowTCGemvKernel/) {
                    if ($4!=256 || $5!~/tensorptrbf16.*ptri8.*ptri8.*tensorptrbf16/) bad=1
                    count[p,$3]++
                    gemv[p]++
                } else if ($5~/DenseGemmKernel/) {
                    dense[p]++
                    if ($5!~/Valuetypef8E4M3FN.*tensorptrf8E4M3FN/) bad=1
                    if ($5~/tensor00o2048111100_/) k2048++
                    else if ($5~/tensor00o4096111100_/) k4096++
                    else if ($5~/tensor00o512111100_/) k512++
                    else bad=1
                }
                else if ($5~/BlockscaledQuantizeLaunch|_gated_rms_norm_mxfp8|SwiGLUMXFP8RowsQuantLaunch/) quant[p]++
                else next
                if ($2<$1 || ($1<b && $2>b)) bad=1
            }
            END {
                if (k2048!=89 || k4096!=40 || k512!=39) bad=1
                for (p=0;p<=1;p++) {
                    if (dense[p]!=(p?0:168) || quant[p]!=(p?0:168) || gemv[p]!=(p?2565:3) ||
                        count[p,40]!=(p?150:0) || count[p,64]!=(p?600:1) || count[p,128]!=(p?1200:1) ||
                        count[p,576]!=(p?150:0) || count[p,772]!=(p?450:0) || count[p,15520]!=(p?15:1))
                        bad=1
                    if (bad) exit 1
                    printf "%s\t%d\t%d\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",dir,r,n,p?"decode":"prefill",
                        dense[p],quant[p],count[p,40],count[p,64],count[p,128],count[p,576],count[p,772],count[p,15520]
                }
            }'
    done
done
