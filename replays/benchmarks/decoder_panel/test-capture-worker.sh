#!/usr/bin/env bash
# Exercise the real capture driver and stream contract without CUDA.
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$work"
mkdir checkpoint
printf '{}' >checkpoint/config.json
printf '{}' >checkpoint/tokenizer.json
printf 'fixture' >checkpoint/model.safetensors
(cd checkpoint && sha256sum config.json tokenizer.json model.safetensors) >manifest
jq -cn --arg tokenizer "$(sha256sum <checkpoint/tokenizer.json|cut -d' ' -f1)" \
    '{tokenizer:$tokenizer,rows:[{id:7,tokens:[13]},{id:3,tokens:[4]}]}' >panel
cat >host <<'SH'
#!/usr/bin/env bash
set -euo pipefail
if [[ $1 == import ]]; then
    mkdir -p "$3/package"
    echo '{"model":"test"}' >"$3/package/muxrt_model.json"
    ln -s "$PWD/stock" "$3/package/worker"
    exit
fi
[[ $1 == stream && $3 == --reuse ]]
if [[ ${EXPECT_INSTALLED:-} == 1 ]]; then
    cmp stock "$(dirname "$2")/package/worker"
else
    cmp candidate "$(dirname "$2")/package/worker"
fi
jq -ecs '
    if map(.id)!=["0","1","2","3"] or map(.input.input_ids[0])!=[13,4,4,13] or
       any(.[]; .input|has("answer") or .top_k!=1 or .max_new_tokens!=1 or .temperature!=0)
    then error("request mismatch") else
    to_entries[] | {ok:{token_ids:[.value.input.input_ids[0]],token_logprobs:[(-.key)]}}
    end' | case ${FAULT:-} in
        missing) sed '1d';;
        invalid) jq -c '.ok.token_logprobs=[null]';;
        *) cat;;
    esac
SH
echo stock >stock
echo candidate >candidate
chmod +x host candidate
run() { bash "$here/capture-worker.sh" host candidate checkpoint manifest panel "$1"; }
reject() {
    if run "$1" >/dev/null 2>/dev/null;then echo "accepted $1" >&2; exit 1; fi
    [[ ! -e $1 ]]
}
run report
grep -qx stock stock
jq -e '(.rows|map(.id)==[7,3] and map(.token)==[13,4] and
    map(.reverse)==[13,4] and map(.reverse_score)==[-3,-2])' report >/dev/null
if run report;then exit 1;fi
FAULT=missing reject short
FAULT=invalid reject null
cat >nvidia-smi <<'SH'
#!/usr/bin/env bash
echo "GPU-abc, Test GPU, 12.0, 595.1, 1234"
if [[ ${FAULT:-} == multi ]];then echo "GPU-123, Test GPU, 12.0, 595.1, 1234";fi
if [[ ${FAULT:-} == drift && -f gpu-start ]];then echo changed;fi
touch gpu-start
SH
chmod +x nvidia-smi
bound() {
    PATH="$PWD:$PATH" bash "$here/capture-worker.sh" --cuda host candidate checkpoint manifest panel "$1"
}
unset CUDA_VISIBLE_DEVICES
bound qualified
jq -e --arg sha "$(sha256sum <host|cut -d' ' -f1)" '
    .target=={host_sha256:$sha,context:1024,sessions:1,
        cuda:{name:"Test GPU",compute_capability:"12.0",driver:"595.1",memory_mib:1234}}' qualified >/dev/null
jq -c 'del(.target)' qualified |cmp - report
for fault in multi drift;do
    rm -f gpu-start
    if FAULT=$fault bound "$fault" 2>/dev/null; then exit 1;fi
    [[ ! -e $fault ]]
done
if CUDA_VISIBLE_DEVICES="" bound hidden 2>/dev/null; then exit 1;fi
[[ ! -e hidden ]]
chmod +x stock
mkdir pair
cp -r checkpoint pair/pt2
cp -r checkpoint pair/onnx
jq -Rn '[inputs|split("  ")|{key:.[1],value:.[0]}]|from_entries |
    {exports:{"decoder.pt2":.["config.json"],"decoder.onnx":.["tokenizer.json"]},
     checkpoints:{pt2:.,onnx:.}}' <manifest >build
graphs() {
    PATH="$PWD:$PATH" EXPECT_INSTALLED=1 bash "$here/capture-graphs.sh" host pair build panel "$1"
}
graphs bundle
jq -e --arg sha "$(sha256sum <stock|cut -d' ' -f1)" '
    .pt2==.onnx and .pt2.worker_sha256==$sha and (.pt2.rows|length)==2' bundle >/dev/null
if graphs bundle;then exit 1;fi
echo changed >pair/onnx/model.safetensors
if graphs corrupt >/dev/null 2>/dev/null; then exit 1;fi
[[ ! -e corrupt ]]
echo changed >checkpoint/model.safetensors
reject mismatch
