#!/usr/bin/env bash
# Read only. Supply the full inspection on standard input.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
cat >"$tmp/input"
screen() { jq -es -f preflight.jq; }
screen <"$tmp/input" >"$tmp/report"
cmp "$tmp/report" preflight.json
jq '.modes' "$tmp/report" | cmp - graph-modes.json
jq -e '(.eligible_for_live_check==false) and
  .missing_plain_graphs==["init","prefill","decode"] and
  .unavailable_sampling=={top_k:1,top_p:1}' "$tmp/report" >/dev/null
# Synthetic metadata exercises only the filter. No worker uses it.
jq '.contract.model_contract.graphs |= map(
      if .kind==8 then .kind=5 | .draft_cursor=null else . end) |
    .ranks[0].execution_graphs |= map(
      if .kind=="speculative" then .kind="decode" | .draft_source="NO_DRAFT" |
        .draft_tokens=null | .verify_tokens=null else . end |
      .speculation_enabled=false)' "$tmp/input" >"$tmp/plain"
screen <"$tmp/plain" | jq -e '.missing_plain_graphs==[] and (.eligible_for_live_check|not)' >/dev/null
allow() { jq '.sampling_defaults |= (.top_k=1 | .ranges.temperature.min=1 | .ranges.top_p.max=1)'; }
allow <"$tmp/input" | screen | jq -e '.unavailable_sampling=={} and (.eligible_for_live_check|not)' >/dev/null
allow <"$tmp/plain" >"$tmp/eligible"
screen <"$tmp/eligible" | jq -e .eligible_for_live_check >/dev/null
jq '.sampling_defaults.ranges.temperature={min:0.5,max:0.9}' "$tmp/eligible" | screen | jq -e '.unavailable_sampling=={temperature:1} and (.eligible_for_live_check|not)' >/dev/null
for change in 'del(.speculation_enabled)' '.speculation_enabled=null' '.draft_tokens=1' \
              '.verify_tokens=2' '.draft_source="MTP"' 'del(.draft_source)'; do
    jq "(.ranks[0].execution_graphs[] | select(.kind==\"decode\")) |= ($change)" "$tmp/eligible" |
        screen | jq -e '.missing_plain_graphs==["decode"] and (.eligible_for_live_check|not)' >/dev/null
done
jq '(.contract.model_contract.graphs[] | select(.kind==5)).draft_cursor={}' "$tmp/eligible" |
    screen | jq -e '.missing_plain_graphs==["decode"] and (.eligible_for_live_check|not)' >/dev/null
for change in '.core.signatures_verified=false' 'del(.contract.model_contract.graphs[0])' '.ranks+=.ranks' \
              '(.contract.model_contract.graphs[] | select(.kind==5)).kind=8' \
              '.ranks[0].execution_graphs[0].name=null | .contract.model_contract.graphs[0].graph=null' \
              '.ranks[0].execution_graphs+=.ranks[0].execution_graphs[:1] | .contract.model_contract.graphs+=.contract.model_contract.graphs[:1]'; do
    if jq "$change" "$tmp/eligible" | screen >/dev/null 2>&1; then exit 1; fi
done
