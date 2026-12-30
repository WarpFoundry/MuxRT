#!/usr/bin/env bash
# Compare Tensor Core activations against the control on the same stream.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected CHECKPOINT LAYOUT PLUGIN.json DEVELOPMENT.json' >&2;exit 2; }
root=$(realpath -e "$1") layout=$(realpath -e "$2")
plugin=$(realpath -e "$3") panel=$(realpath -e "$4")
here=$(realpath -e "$(dirname "$0")")
cd "$here"
[[ $(sha256sum <"$panel"|cut -d' ' -f1) == 1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775 ]]
[[ $(sha256sum <"$plugin"|cut -d' ' -f1) == "$(awk '$2=="pair/package/plugin.json"{print $1}' ../preloaded-pairs/binaries.sha256)" ]]
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
cuda=${CUDA_HOME:-/usr/local/cuda}
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1p')
tree=$(git rev-parse --show-toplevel)
mm=extensions/mixed-moe
bash ../verify-input.sh "$root" | cmp - ../vocabulary-rounding/verified.txt
git -C "$tree" archive bfaa99a7 "$mm" | tar -x -C "$tmp"
gzip -dc shadow.patch.gz | (cd "$tmp";git apply -)
"$cuda/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -arch=sm_120 \
    -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
    "$tmp/$mm/stream.cu" -o "$tmp/stream"
jq -c '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" |
    "$tmp/stream" "$root" "$layout" --execution "$plugin" "$gpu" >"$tmp/rows"
jq -es --slurpfile p "$panel" '[to_entries[]|.key as $i | .value |
    {id:$p[0].rows[$i].id,pick:.token_ids[0],stats}]' "$tmp/rows" >"$tmp/result"
gzip -dc rows.json.gz | cmp - "$tmp/result"
bash ../verify-input.sh "$root" | cmp - ../vocabulary-rounding/verified.txt
bash check.sh
"$cuda/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -arch=sm_120 \
    -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
    -DMUXRT_EXPERIMENTAL_GATE_REPLAY "$tree/$mm/stream.cu" -o "$tmp/paired-stream"
jq -c '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" |
    "$tmp/paired-stream" "$root" "$layout" --execution "$plugin" "$gpu" --raw-logits >"$tmp/full.f32"
(cd "$tmp";sha256sum -c "$here/full.sha256")
bash ../verify-input.sh "$root" | cmp - ../vocabulary-rounding/verified.txt
