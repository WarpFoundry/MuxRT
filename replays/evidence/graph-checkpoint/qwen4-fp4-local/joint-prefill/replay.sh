#!/usr/bin/env bash
# Run only the frozen development panel on SM120a.
set -euo pipefail
[[ $# == 3 ]] || { echo "expected MODEL LAYOUT QUESTIONS.json" >&2;exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
mm=extensions/mixed-moe
mx=replays/benchmarks/decoder_panel/mx-tile
git -C "$root" archive cf757571 "$mm" "$mx" src/platform/native/include \
    src/plugins/devices/cuda/native/include src/plugins/llm/execution/native/include |tar -x -C "$tmp"
gzip -dc joint.patch.gz | patch --batch --fuzz=0 -s -p1 -d "$tmp/$mm"
cp ../mx-span/mx_span.cuh "$tmp/$mm/"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 --default-stream per-thread \
    -gencode arch=compute_120a,code=sm_120a -DMUXRT_EXPERIMENTAL_GATE_REPLAY \
    -I"$tmp/src/platform/native/include" -I"$tmp/src/plugins/devices/cuda/native/include" \
    -I"$tmp/src/plugins/llm/execution/native/include" -I"$tmp/$mx" "$tmp/$mm/stream.cu" -o "$tmp/stream"
jq --slurpfile plan ../input-cache/inputs.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$tmp/$mm/plugin.json" >"$tmp/plugin.json"
jq -ce "[.rows[].id]" "$panel" |cmp - <(jq -c "[.rows[][0]]" ../routed-batches/questions-tokens.json)
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$tmp/input"
(cd "$tmp";sha256sum input plugin.json) | cmp - <(grep -v '  stream$' binaries.sha256)
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n 1p)
bash ../verify-input.sh "$model" | cmp - verified.txt
"$tmp/stream" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" <"$tmp/input" >"$tmp/result"
bash ../verify-input.sh "$model" | cmp - verified.txt
jq -es -f picks.jq "$tmp/result" | cmp - picks.json
