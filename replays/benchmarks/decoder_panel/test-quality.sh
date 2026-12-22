#!/bin/bash
set -euo pipefail
base=replays/evidence/graph-checkpoint/native-hybrid/quality.json
compare() { jq -es -f "$(dirname "$0")/quality-regression.jq" "$base" -; }
compare <"$base"
for edit in '
  ([.answers[]|select(.correct)][0].id) as $id |
  ([.answers[]|select(.correct|not)][0].id) as $other |
  (.answers[]|select(.id==$id or .id==$other).correct) |= not
' '.answers[1].id=.answers[0].id' '.answers|=reverse' '.panel_sha256=.source_sha256' '.correct+=1'; do
    if jq "$edit" "$base" | compare 2>/dev/null; then
        echo "Accepted a regression or a mismatched report" >&2
        exit 1
    fi
done
