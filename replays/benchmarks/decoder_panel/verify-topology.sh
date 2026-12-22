#!/usr/bin/env bash
# Replay two compiled checkpoints against one frozen SDK and service installation.
set -euo pipefail
expected=
verifier=
if [[ ${1:-} == --verifier ]]; then
    verifier=$(realpath -e "${2:?SDK verification executable}")
    shift 2
fi
if [[ ${1:-} == --expected-inputs ]]; then
    expected=$(realpath -e "${2:?frozen input manifest}")
    shift 2
fi
[[ $# == 3 ]] || { echo "expected [--verifier FILE] [--expected-inputs SHA256_FILE] HOST FIXTURE NEW_REPORT_DIR" >&2; exit 2; }
host=$(realpath -e "$1")
fixture=$(realpath -e "$2")
mkdir "$3"
out=$(realpath "$3")
bin=$(dirname "$host")
verifier=${verifier:-$bin/verify_generation}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
unset MUXRT_MODEL_PLUGINS MUXRT_DEVICE_PLUGINS
export MUXRT_CACHE="$work/cache"
manifest() {
    (cd "$bin/.." && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum)
}
manifest >"$out/installed.sha256"
(cd "$fixture" && sha256sum prompts.json reference.json {pt2,onnx}/{config.json,model.safetensors,tokenizer.json}) >"$out/inputs.sha256"

if [[ -n $expected ]] && ! cmp -s "$expected" "$out/inputs.sha256"; then
    echo "fixture differs from frozen prompts, reference or checkpoint" >&2
    exit 2
fi
for name in config.json model.safetensors tokenizer.json; do
    cmp "$fixture"/{pt2,onnx}/"$name"
done
sha256sum <"$verifier" >"$out/verifier.sha256"
# Device discovery is relative to the SDK executable. Pair it with the
# installed probe without adding any files to the verified installation.
cp "$verifier" "$work/verify_generation"
cp "$bin/muxrt-cuda-probe" "$work/"
sha256sum <"$work/verify_generation" | cmp - "$out/verifier.sha256"
for kind in pt2 onnx; do
    target="$work/$kind"
    PATH="$bin" "$host" import "$fixture/$kind" "$target" --context-tokens 1024 >&2
    PATH="$bin" "$work/verify_generation" "$host" "$target/deploy.json" "$fixture/prompts.json" >"$out/$kind.json"
    model=$(jq -er .model "$target/package/muxrt_model.json")
    # Compare complete replies against the unsplit SDK run, including
    # sub-tile grants on graphs with no blocked recurrent state.
    caps='[512,127,17,15,7,1]'
    jq -c --arg name "$model" --argjson caps "$caps" '
        to_entries[] | .key as $i | .value as $prompt | $caps[] as $cap |
        {id:"\($i)-\($cap)",task:"generate",model:$name,trace:true,
         input:{input_ids:$prompt,prefill_chunk:$cap,max_new_tokens:8,
                top_k:1,temperature:0,return_logprobs:true}}' "$fixture/prompts.json" |
        PATH="$bin" "$host" stream "$target/deploy.json" --reuse |
        jq -es --argjson caps "$caps" --slurpfile p "$fixture/prompts.json" --slurpfile sdk "$out/$kind.json" '
            ($caps|length) as $width |
            if length!=($p[0]|length)*$width then error("missing split replay") else . end |
            [to_entries[] | .key as $i | .value | ($i/$width|floor) as $q | $caps[$i%$width] as $cap |
             ([0]+[.trace[] | select(.phase=="prefill") | .resources.cached_tokens]) as $ends |
             if $ends[-1]!=($p[0][$q]|length) or any(range(1;($ends|length)); . as $j |
                   ($ends[$j]-$ends[$j-1]) | .<=0 or .>$cap)
             then error("invalid split progress") else
                {prompt:$q,cap:$cap,changed:(.ok!=$sdk[0].answers[$q])} end] |
            {requests:length,caps:$caps,changed:map(select(.changed))}' >"$out/$kind-windows.json"
    jq -e '.changed==[]' "$out/$kind-windows.json" >/dev/null
    jq -nc --arg name "$model" --slurpfile p "$fixture/prompts.json" --slurpfile r "$fixture/reference.json" '
      if ($p|length)!=1 or ($r|length)!=1 or ($p[0]|length)!=($r[0]|length) or
         any($r[0][]; type!="array" or length!=8 or any(.[];type!="number" or .<0 or .!=floor))
      then error("invalid reference") else
      range(0;($p[0]|length)) as $i | range(0;8) as $j |
      {id:"\($i)-\($j)",task:"generate",model:$name,input:{input_ids:($p[0][$i]+$r[0][$i][:$j]),
       max_new_tokens:1,top_k:1,temperature:0,return_logprobs:true}} end' |
        PATH="$bin" "$host" stream "$target/deploy.json" --reuse >"$out/$kind-prefix.jsonl"
done
cmp "$out/pt2.json" "$out/onnx.json"
cmp "$out/pt2-windows.json" "$out/onnx-windows.json"
cmp "$out/pt2-prefix.jsonl" "$out/onnx-prefix.jsonl"
manifest | cmp - "$out/installed.sha256"
sha256sum <"$verifier" | cmp - "$out/verifier.sha256"
(cd "$fixture" && sha256sum -c - <"$out/inputs.sha256") >&2
jq -es --slurpfile s "$fixture/reference.json" --slurpfile t "$out/pt2.json" '
    if length!=8*($s[0]|length) or length==0 or ($t[0].answers|length)!=($s[0]|length) or
       any(.[];(.ok.token_ids|length)!=1 or (.ok.token_logprobs|length)!=1 or
             (.ok.token_ids[0]|type!="number" or .<0 or .!=floor) or
             (.ok.token_logprobs[0]|type!="number" or (isfinite|not) or .>0))
    then error("invalid full prefix replay") else . end |
    [to_entries[] | .key as $i | ($i/8|floor) as $j | ($i%8) as $n |
        $s[0][$j] as $source | $t[0].answers[$j].token_ids as $inc |
        {prompt:$j,step:$n,expected:$source[$n],full:.value.ok.token_ids[0],
         incremental:$inc[$n],same_prefix:($inc[:$n]==$source[:$n])}] |
    {positions:length,matching_prefix:map(select(.same_prefix))|length,
     full_mismatches:map(select(.expected!=.full)),
     incremental_mismatches:map(select(.same_prefix and .incremental!=.expected)),
     state_mismatches:map(select(.same_prefix and .incremental!=.full))}
' "$out/pt2-prefix.jsonl" >"$out/comparison.json"
cat "$out/comparison.json"
jq -e '.full_mismatches==[] and .incremental_mismatches==[] and .state_mismatches==[]' "$out/comparison.json" >/dev/null
