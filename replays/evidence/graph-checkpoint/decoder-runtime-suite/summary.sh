#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
export LC_ALL=C
jq -er '
  . as $run |
  ("smol","qwen") as $model | ("vllm","sglang") as $peer |
  .workloads[$model].references[$peer] |
  .quality as $q | .by_prompt_tokens["512"] |
  if $q.questions != 384 or $q.totals.onnx != $q.totals.pt2 or
     (.first_ms * .first_speedup * .decode_speedup * .decode_ids_per_s) <= 0
  then error("invalid paired measurement") else . end |
  [(if $model=="smol" then "SmolLM2-135M-Instruct" else "Qwen3-0.6B" end),
   ((if $peer=="vllm" then "vLLM " else "SGLang " end)+$run.setup.versions[$peer]),
   .first_ms*.first_speedup,.first_ms,.decode_ids_per_s/.decode_speedup,.decode_ids_per_s,
   .reference_peak_mib,.peak_mib,$q.totals[$peer].correct,$q.totals.onnx.correct,
   ($q.changes_from[$peer].lost|length)] | @tsv
' suite.json | awk -F '\t' '{
  printf "| %s | %s | %.2f / %.2f | %.1f / %.1f | %d / %d | %d / %d | %d |\n", $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11
}'
