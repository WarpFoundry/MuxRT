#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gzip -dc trace.jsonl.gz | jq -es --slurpfile ref <(gzip -dc ../projection-span/final.jsonl.gz) '
  def inputs:map([.sample,.warmup,.prompt]);
  if length!=9 or inputs!=($ref|inputs) or
    any(.[];(.result.ids|length)!=16 or (.result.token_logprobs|length)!=16)
  then error("trace inputs or lengths") else
  [range(9) as $i|.[$i] as $a|$ref[$i] as $b|
    {tokens:($a.prompt|length),warmup:$a.warmup,
     equal_ids:($a.result.ids==$b.result.ids),
     equal_scores:($a.result.token_logprobs==$b.result.token_logprobs)}]
  end'
