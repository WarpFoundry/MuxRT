#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c captures.sha256
for f in {1..9}.json;do
    model=$(jq -er .model "$f")
    scored=$(jq -c .scored "$f")
    profile=plain
    if [[ $model == Qwen3.5-* ]]; then profile=hybrid; fi
    worker=$(awk -v path="plugins/$profile/worker" '$2==path{print $1}' binaries.sha256)
    jq -c '.samples[]|{ok:.full},{partial:.first},{partial:.second},{ok:.resumed}' "$f" |
        jq -es --arg model "$model" --argjson scored "$scored" --arg worker "$worker" \
          -f ../../../benchmarks/decoder_panel/resume.jq | cmp - "$f"
done
jq -es '
  map(.model)==["SmolLM2-135M-Instruct","Qwen3-0.6B","Llama-3.2-1B-Instruct",
    "SmolLM2-1.7B-Instruct","Llama-3.2-3B-Instruct","Qwen3-4B","Qwen3.5-0.8B","Qwen3.5-2B","Qwen3.5-4B"] and
  all(.[]; .scored==(.model|startswith("Qwen3.5-")) and
    [.samples[].length]==[16,128,512,513,1009])
' {1..9}.json >/dev/null
jq -es '
  . as [$life,$a,$b] |
  $life.resume.cancelled==[$a.model,$b.model] and $life.resume.segments==[1,7,8] and
  $life.isolated.models==$life.resume.cancelled and $life.isolated.input_ids==[range(16;32)] and
  $life.isolated.token_ids==[$a.samples[0].full.token_ids,$b.samples[0].full.token_ids] and
  ($life.isolated.token_ids|unique|length)==2 and
  [$life.progress[].cycles]==[100,200,300] and ($life.worker_memory|length)==2 and
  all($life.worker_memory[];.samples>2 and .min_mib>0 and .min_mib==.max_mib and
      .first_mib==.min_mib and .last_mib==.max_mib)
' paired.json 8.json 9.json >/dev/null
echo 'Nine checkpoints and shared-service report verified.'
