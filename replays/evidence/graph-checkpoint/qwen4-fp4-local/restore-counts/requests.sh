#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Match the start of the independent control run, then switch to
# the original five rounds with fresh measured requests.
bash ../aligned-prefill/requests.sh "$1" | sed -n '1,45p'
gzip -dc ../input-cache/inputs1.jsonl.gz | jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}'
