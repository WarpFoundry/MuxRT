#!/bin/bash
# Run from the repository root with installed Whisper and dense CUDA plugins.
set -euo pipefail
bin=$1
models=$2
wav=$3
out=$4
mkdir -p "$out"
tools=replays/benchmarks/native_stock
export MUXRT_CPU_PLACEMENT=pair
for panel in speech qk-norm plain; do
    for name in before1 after1 after2 before2; do
        unset MUXRT_CUDA_GRAPH_TRANSFERS
        if [[ $name == after* ]]; then export MUXRT_CUDA_GRAPH_TRANSFERS=1; fi
        target="$out/$panel-$name.json"
        if [[ $panel == speech ]]; then
            python "$tools/speech_pairs.py" "$models/whisper-tiny" "$wav" "$target" --native "$bin"
        else
            model=Qwen3-0.6B
            limit=4096
            if [[ $panel == plain ]]; then model=SmolLM2-1.7B-Instruct; limit=6144; fi
            python "$tools/client_burst.py" "$models/$model" "$target" --binary "$bin" \
                --sequence-profile "extensions/dense-cuda/$panel/plugin.json" \
                --seed 94724631 --width 4 --budget-mib "$limit" --isolate-first
        fi
        echo "$panel $name"
    done
done
python "$tools/check_graph_transfer.py" "$out"
