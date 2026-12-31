#!/usr/bin/env bash
# Diagnostic only. Always use a private build of the pinned Flare sources.
set -euo pipefail
early=false
trial=
usage(){ echo "expected [--first-path | --trial PATCH.gz] MODEL LAYOUT CORE FLARE_SOURCE FLARE PUBLISHER TRUST NEW_OUTPUT_DIR" >&2;exit 2; }
case ${1:-} in
    --trial) [[ $# == 10 ]] || usage;trial=$(realpath -e "$2");early=true;shift 2;;
    --first-path) early=true;shift;;
esac
[[ $# == 8 ]] || usage
q=$(realpath -e "$1")
layout=$(realpath -e "$2")
CORE=$(realpath -e "$3")
src=$(realpath -e "$4")
FLARE=$(realpath -e "$5")
PUBLIC=$(realpath -e "$6")
trust=$(realpath -e "$7")
out=$(realpath -m "$8")
mkdir "$out"
cd "$(dirname "$0")/../../../../.."
mm=extensions/mixed-moe
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
z=$e/graph-match
observer=$z
row_bytes=1327104
patch_file=$e/graph-drift/capture.patch.gz
if $early;then
    observer=$e/first-path
    row_bytes=$((53312*256))
    patch_file=$observer/native.patch.gz
fi
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
check_core(){
    (cd "$CORE";head -3 "$OLDPWD/$e/first-mix/core.sha256"|sha256sum --strict -c -)
}
check_core
[[ $(sha256sum <"$FLARE"|cut -d' ' -f1) == 2062c7111cee22c8899e34587e7bfef5368468d1fd127308f44bc6ff7f68c811 ]]
mkdir "$g/tree"
git -C "$src" archive 22853e7540442a10958619f8ce3394e18d464ea2 |tar -xC "$g/tree"
file=$g/tree/helios/src/runtime_core/mod.rs
[[ $(sha256sum <"$file"|cut -d' ' -f1) == d5cab7e264a07cbcf63f39704e265ab1f3a3b412ad6ee2642c8ff61973bb5ebe ]]
sed -i '2835a\                let mut taps = Vec::new();
2868r '"$observer"'/taps
2995r '"$observer"'/copies' "$file"
CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$g/target" \
    cargo build --manifest-path "$g/tree/flare-cli/Cargo.toml" --locked --bin flare -j6
scope(){ systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 "$@"; }
verify(){
    bash "$e/verify-input.sh" "$q" |cmp - "$e/first-mix/verified.txt"
    [[ $(sha256sum <"$layout"|cut -d' ' -f1) == fb5fd7102dbd3c1f089324da81520e4a107db4c0fa37689a12633feb3feb41fb ]]
}
verify
gzip -dc "$e/input-cache/inputs1.jsonl.gz" |jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}' >"$g/speed"
jq --slurpfile plan "$e/pinned-preload/plan.json" '.source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256)) | .compute_mode="uniform-matrix"' "$mm/plugin.json" >"$g/plugin.json"
(cd "$g";sha256sum plugin.json speed) |cmp - <(sed -n '2p;4p' "$e/mapped-promotion/native.sha256")

compile(){
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -DMUXRT_UNIFORM_MATRIX -DMUXRT_EXPERIMENTAL_MATRIX \
        -gencode arch=compute_120a,code=sm_120a -Isrc/platform/native/include \
        -Isrc/plugins/devices/cuda/native/include -Isrc/plugins/llm/execution/native/include \
        "$1/stream.cu" -o "$g/$2"
    strip --strip-debug "$g/$2"
}

jq -sc '[.[]|select(.input_ids|length==128)]|unique_by(.input_ids)[]|.max_new_tokens=1|.continuation=[]' "$g/speed" >"$g/request"
cp -r "$mm" "$g/control"
gzip -dc "$patch_file" |patch -s -d "$g/control" -p1 --fuzz=0
compile "$g/control" control.bin
scope env MUXRT_VALUES="$g/mux" MUXRT_RESIDUALS="$g/control.trace" "$g/control.bin" "$q" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/request" >"$g/control.out" 2>"$g/control.log"
jq -es 'length==7 and all(.[];.error==null)' "$g/control.out"
touch "$g/blank.toml"
serve() (
label=$1
binary=$2
port=18981
if curl -s --noproxy '*' --max-time 1 http://127.0.0.1:$port/v1/models >/dev/null;then exit 1;fi
cp "$trust" "$g/trust"
pid=
trap 'if [[ -n "$pid" ]];then kill -TERM "$pid" 2>/dev/null||:;wait "$pid"||:;fi;if [[ -f "$g/trust" ]];then unlink "$g/trust";fi' EXIT
RESIDUAL_FILE="$g/rows" "$binary" --config "$g/blank.toml" run "$CORE/model.safetensors" --publisher-keys "$PUBLIC" --trust-store "$g/trust" --verify-weights --deployment gb206-tp1-pool --offline --no-advertise --host 127.0.0.1 --port "$port" --served-model-name reference --max-concurrency 1 --mtp-draft-tokens 0 --kv-cache-limit 2048 --kv-cache-extend off --prefix-cache-memory 0 --prefix-cache-disk-limit 0 --lossless-kv-compression off --embedding-table-storage disk --embedding-table-cache-size 0 >"$g/$label.log" 2>&1 &
pid=$!
deadline=$((SECONDS+300))
until curl --noproxy '*' -sf --max-time 2 http://127.0.0.1:$port/v1/models >"$g/models";do
    kill -0 "$pid" || { tail -10 "$g/$label.log";exit 1; }; ((SECONDS<deadline))||exit 1;sleep 1
done
if [[ $label == observed ]];then [[ $(stat -c %s "$g/rows") == $row_bytes ]];fi
for pass in 1 2;do
    while read -r req;do
        jq -c '{model:"reference",prompt:.input_ids,max_tokens:1,stream:false,ignore_eos:true,seed:0,temperature:1,top_k:1,top_p:1,logprobs:5,return_tokens_as_token_ids:true}' <<<"$req" | curl -q --noproxy '*' -fsS --max-time 90 -H 'Content-Type: application/json' --data-binary @- "http://127.0.0.1:$port/v1/completions"| jq -ce 'select(.usage.prompt_tokens==128 and .usage.completion_tokens==1)' >>"$g/$label$pass"
        if [[ $label == observed ]];then cat "$g/rows" >>"$g/values$pass";fi
    done <"$g/request"
done
kill -INT "$pid"
wait "$pid"||test $? = 130
pid=
)
serve observed "$g/target/debug/flare"
serve plain "$FLARE"
verify
check_core
for run in observed1 observed2 plain1 plain2;do
    jq -Sc '.choices[0].logprobs' "$g/$run" |cmp - "$z/reference.jsonl"
done
grep '^residual ' "$g/observed.log" |cmp - "$observer/nodes.txt"
jq -c '[.token_ids[0],.logits[0]]' "$g/control.out" |cmp - "$z/muxrt.jsonl"
cmp "$g/values1" "$g/values2"
[[ $(split -b "$row_bytes" --filter=sha256sum "$g/values1" |sort -u |wc -l) == 7 ]]
if $early;then
    g++ -std=c++17 -O2 "$observer/compare.cpp" -o "$g/compare"
    "$g/compare" "$g/values1" "$g/mux" >"$out/report.json"
    (cd "$g";sha256sum --strict -c "$OLDPWD/$observer/files.sha256")
    cmp "$out/report.json" "$observer/report.json"
    g++ -std=c++17 -ffp-contract=off -O2 "$observer/initial.cpp" -o "$g/initial"
    "$g/initial" <"$g/values1" |cmp - "$observer/initial.txt"
    bash "$observer/blocks.sh" "$q" "$layout" "$g/values1" >"$out/blocks.json"
    if [[ -n $trial ]];then
        cp -r "$mm" "$g/candidate"
        gzip -dc "$trial" |patch -s -d "$g/candidate" -p1 --fuzz=0
        gzip -dc "$patch_file" |patch -s -d "$g/candidate" -p1 --fuzz=0
        compile "$g/candidate" trace.bin
        scope env MUXRT_VALUES="$g/candidate.raw" "$g/trace.bin" "$q" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/request" >"$g/candidate.out" 2>"$g/candidate.log"
        jq -es 'length==7 and all(.[];.error==null)' "$g/candidate.out"
        jq -c '[.token_ids[0],.logits[0]]' "$g/candidate.out" >"$out/candidate.jsonl"
        "$g/compare" "$g/values1" "$g/candidate.raw" >"$out/candidate.json"
        (cd "$g";sha256sum candidate.raw) >"$out/candidate.sha256"
        verify
    fi
    exit 0
fi
g++ -std=c++17 -O2 "$z/pack.cpp" -o "$g/pack"
"$g/pack" "$e/pinned-preload/plan.json" "$g/request" "$g/values1" >"$g/reference.trace"
(cd "$g";sha256sum --strict -c "$OLDPWD/$z/files.sha256")
cp "$e/pinned-preload/plan.json" "$out/plan.json"
cp "$g/"{request,control.trace,reference.trace} "$out/"
