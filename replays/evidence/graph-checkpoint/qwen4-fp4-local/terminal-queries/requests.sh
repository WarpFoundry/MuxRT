#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gzip -dc ../input-cache/inputs1.jsonl.gz | jq -sc '
  [unique_by(.prompt|length)[]|{input_ids:.prompt,max_new_tokens:1,step:512}] as $p |
  (range(10) | $p[]),
  ([[1,1],[7,7],[8,8],[17,8],[31,16],[129,128],[297,512],[512,128]][] |
   {input_ids:$p[-1].input_ids[:.[0]],step:.[1],max_new_tokens:4})'
