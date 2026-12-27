#!/usr/bin/env bash
# Read-only identity check. Run before and after each engine.
set -euo pipefail
[[ $# == 1 ]] || { echo "usage: bash verify-input.sh CHECKPOINT" >&2; exit 2; }
manifest=$(realpath -e "$(dirname "$0")/input.sha256")
cd -- "$1"
sha256sum --strict --check "$manifest"
jq -e '.model_type=="qwen4_moe" and .quantization_config.quant_algo=="MIXED_PRECISION"' config.json >/dev/null
jq -e --slurpfile source export-manifest.json '
  .metadata.total_size==$source[0].payload_bytes and
  (.weight_map|length)==$source[0].tensors and
  (.weight_map|values|[.[]]|unique|length)==$source[0].shards
' model.safetensors.index.json >/dev/null
echo "Checkpoint identity verified. Runtime parity requires separate evidence."
