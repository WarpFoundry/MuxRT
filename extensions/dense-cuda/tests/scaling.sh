#!/usr/bin/env bash
# Usage: scaling.sh UNPACKED_RELEASE LLAMA_3_2_CHECKPOINT
set -euo pipefail
plugin=$(realpath -e "$1/plugins/plain")
model=$(realpath -e "$2")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
ln -s "$model"/*.safetensors "$work/"
if [[ -e $model/model.safetensors.index.json ]];then
    ln -s "$model/model.safetensors.index.json" "$work/"
fi
inspect(){ "$plugin/worker" --inspect "$work" "$plugin/plugin.json" >/dev/null; }
cp "$model/config.json" "$work/config.json"
inspect
for rule in '.rope_scaling.factor=0' '.rope_scaling.low_freq_factor=0' \
            '.rope_scaling.high_freq_factor=.rope_scaling.low_freq_factor' \
            '.rope_scaling.original_max_position_embeddings=0' \
            '.rope_scaling.rope_type="unknown"' '.rope_parameters=.rope_scaling';do
    jq "$rule" "$model/config.json" > "$work/config.json"
    if inspect;then echo "accepted $rule" >&2; exit 1;fi
done
