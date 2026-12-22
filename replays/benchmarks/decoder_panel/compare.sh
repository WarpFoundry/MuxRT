#!/bin/bash
# Run from the MuxRT source root with a local decoder_panel report.
set -euo pipefail
base=replays/evidence/graph-checkpoint/paired-stream
{
    cat "${1:?expected decoder_panel JSON}"
    echo
    for file in replays/evidence/agent-mix/channel/labels.json.gz "$base"/{vllm,sglang}-{answers,perf}.json.gz; do
        gzip -dc "$file"
        echo
    done
} | jq -es -f "$(dirname "$0")/compare.jq"
