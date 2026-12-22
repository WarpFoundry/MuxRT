#!/usr/bin/env bash
# Compare isolated decoder bundles produced from the same standard export pair.
set -euo pipefail
pt=$(realpath -e "${1:?standalone Torch Export bundle}")
onnx=$(realpath -e "${2:?standalone ONNX bundle}")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cmp "$pt/bin/muxrt" "$onnx/bin/muxrt"
cmp "$pt/package/worker" "$onnx/package/worker"
cmp "$pt/tokenizer.json" "$onnx/tokenizer.json"
cmp "$pt/package/weights.bin" "$onnx/package/weights.bin"
for format in pt2 onnx; do
    root=$pt
    if [[ $format == onnx ]]; then root=$onnx; fi
    jq -e --arg format "$format" '.planned_from==$format and (.sources|keys)==[$format]' \
        "$root/sources.json" >/dev/null
    name=$(jq -er .model "$root/package/muxrt_model.json")
    jq -nc --arg name "$name" '
        16,128,512 | . as $n | {model:$name,id:($n|tostring),task:"forward",
          input:{token_ids:[range(0;$n)|(.%97)+16],max_new_tokens:1,more_generation:true}},
          {sequence:0,end:true,data:{max_new_tokens:15}}
    ' | PATH="$root/bin" "$root/bin/muxrt" stream "$root/deploy.json" --reuse >"$work/$format"
done
jq -es --slurpfile peer "$work/onnx" '
    def result:
      . as $rows |
      if length!=6 then error("missing stream replies") else
      [range(3) as $i |
        $rows[$i*2].partial.token_ids as $first |
        $rows[$i*2+1].ok.token_ids as $ids |
        if ($ids|length)==16 and $first==$ids[:1] and
            all($ids[]; type=="number" and floor==. and .>=0)
        then {length:[16,128,512][$i],ids:$ids}
        else error("invalid continuation") end]
      end;
    result as $ids | if $ids==($peer|result) then $ids else error("different IDs") end
' "$work/pt2"
