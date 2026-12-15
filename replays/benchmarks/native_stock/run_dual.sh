#!/bin/bash
# Usage: run_dual.sh BINARY CATALOG MODELS WAV VLLM_PYTHON WHISPER_PYTHON CT2_CHECKPOINT NEW_RESULTS
set -euo pipefail
: "${ASR_LD:?Set ASR_LD to the CUDA BLAS library path for CTranslate2}"
export HF_HUB_OFFLINE=1
tools=$(dirname "$0")
out=$8
mkdir "$out"
python3 "$tools/dual_weights.py" "$2" "$3" > "$out/weights.json"
args=("${@:1:7}")
run_dual_trial() {
    local engine=$1 key=$2
    shift 2
    python3 "$tools/dual.py" "$engine" "${args[@]}" "$out/$key.json" "$@" >"$out/$key.log" 2>&1
    if [[ $engine == external ]]; then
        grep -F 'GPU KV cache size: 2,048 tokens' "$out/$key.log"
    fi
    gzip -n "$out/$key.json"
}
run_dual_trial native 1-native
run_dual_trial external 1-external
run_dual_trial external 2-external --period 300 3000
run_dual_trial native 2-native --period 300 3000
run_dual_trial native 3-native
run_dual_trial external 3-external
run_dual_trial independent independent
python3 "$tools/check_dual.py" "$out" > "$out/summary.json"
