#!/bin/bash
# Compare real requests in isolation and in batches using the shipped binary.
set -euo pipefail
app=$(realpath "$1")
model=$(realpath "$2")
out=${3:?expected new result directory}
mkdir "$out"
out=$(realpath "$out")
unset MUXRT_MODEL_PLUGINS
export MUXRT_CACHE=${MUXRT_CACHE:-"$out/cache"}
"$app/bin/muxrt" import "$model" "$out/pair"
name=$(jq -r .model "$out/pair/package/muxrt_model.json")
cp -a "$out/pair" "$out/single"
jq '.targets.cuda.max_sessions=1 | .targets.cuda.step_batch.generate=1' \
  "$out/pair/package/muxrt_model.json" > "$out/single/package/muxrt_model.json"
gzip -cd replays/evidence/dflash-decode/qwen3-4b/ar.jsonl.gz |
  jq -c 'select(.repeat==0)' > "$out/reference"
jq -c --arg model "$name" '{id,$model,task:"generate",trace:true,input:{input_ids:.input_ids[0],max_new_tokens:64}}' \
  "$out/reference" > "$out/requests"
for mode in single pair; do
  "$app/bin/muxrt" run "$out/$mode/deploy.json" <"$out/requests" >"$out/$mode.jsonl"
done
jq -es --slurpfile single "$out/single.jsonl" --slurpfile ref "$out/reference" '
  def width: [.[].trace[].batch_width] | max;
  def outputs: sort_by(.id) | map([.id,.ok.token_ids]);
  if (length != 16 or ($ref|length) != 16 or ($single|width) != 1 or width != 2
      or outputs != ($single|outputs) or any(.[];(.ok.token_ids|length)!=64)
      or (map(.id)|sort) != ($ref|map(.id)|unique))
  then error("missing result, incorrect width or serial and batched outputs differ") else
  map(. as $x | ($ref[]|select(.id==$x.id)) as $r |
    {id, first_difference: ([range(64) | select($x.ok.token_ids[.]!=$r.token_ids[0][.])] | first)})
  | sort_by(.id) end' "$out/pair.jsonl" > "$out/comparison.json"
cat "$out/comparison.json"
