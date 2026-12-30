#!/usr/bin/env bash
# Diagnostic only. These forced sequences are never a throughput or
# question score. Use the pinned native stream with an isolated tree.
set -euo pipefail
[[ $# == 2 ]] || { echo "expected CHECKPOINT LAYOUT" >&2; exit 2; }
q=$(realpath -e "$1")
layout=$(realpath -e "$2")
cd "$(dirname "$0")"
here=$PWD
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
m=$(git rev-parse --show-toplevel)
mm=extensions/mixed-moe
git -C "$m" archive 9d105b55 "$mm" src/platform/native/include src/plugins/devices/cuda/native/include | tar -xC "$g"
gzip -dc replay.patch.gz | patch -s -p1 -d "$g"
(cd "$g"; "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -arch=sm_120a \
    -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include "$mm/stream.cu" -o stream)
jq --slurpfile p ../input-cache/inputs.json \
    '.source_sha256=$p[0].source_sha256|.execution=($p[0]|del(.source_sha256))' "$g/$mm/plugin.json" >"$g/plugin.json"
gzip -dc ../input-cache/inputs1.jsonl.gz |jq -sc 'unique_by(.sample)[]|{input_ids:.prompt,policy:0,max_new_tokens:16}' >"$g/requests"
gzip -dc ../{gb206-replay,scattered-reads}/{pairs,device}/jsonl.gz | jq -c '
    select(.engine=="local-flare" and .warmup==false) |
    range(3) as $p|{input_ids:.prompt,policy:$p,max_new_tokens:16,forced:.result.ids}' >>"$g/requests"
bash ../verify-input.sh "$q" | cmp - verified.txt
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n '1p')
systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=512M \
    "$g/stream" "$q" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/requests" |
    jq -c '{token_ids,ref_logp}' | cmp - <(gzip -dc "$here/results.jsonl.gz")
bash ../verify-input.sh "$q" | cmp - verified.txt
