#!/usr/bin/env bash
# One standalone reference run with an already trusted local publisher.
set -euo pipefail
[[ $# == 7 && ( $7 == edge || $7 == wide ) && $6 =~ ^[1-9][0-9]{0,4}$ && $6 -le 65535 ]] ||
    { echo 'expected FLARE CORE PUBLIC TRUST DEVELOPMENT.json PORT edge|wide' >&2;exit 2; }
flare=$(realpath -e "$1")
core=$(realpath -e "$2")
pub=$(realpath -e "$3")
trust=$(realpath -e "$4")
panel=$(realpath -e "$5")
port=$6
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
umask 077
g=$(mktemp -d)
pid=
stop(){
    if [[ -n $pid ]];then kill -TERM "$pid" 2>/dev/null || true;wait "$pid" || true;pid=;fi
}
trap 'stop;find "$g" -depth -delete' EXIT
sha256sum <"$flare"|cut -d' ' -f1 |cmp - <(awk '$2=="flare"{print $1}' ../gb206-replay/binaries.sha256)
here=$PWD
(cd "$core";head -3 "$here/../first-mix/core.sha256"|sha256sum --strict --check >&2)
c++ -O2 ../reference-lengths/clock.cpp -o "$g/clock"
sed '/^extern "C" int InitializeInjection/e cat batches.inc
/^extern "C" int InitializeInjection/a\    enable_batches();
' "$root/replays/benchmarks/native_stock/kernel_trace.cpp" >"$g/count.cpp"
c++ -O2 -shared -fPIC -I"$CUDA_HOME/include" -I"$CUPTI_ROOT/include" "$g/count.cpp" \
    "$CUPTI_ROOT/lib/libcupti.so.13" -Wl,-rpath,"$CUPTI_ROOT/lib" -o "$g/count.so"
mkdir "$g/trace"
: >"$g/empty.toml"
cp "$trust" "$g/trust.toml"
url=http://127.0.0.1:$port
ready(){ curl -q --max-time 2 --noproxy '*' -fsS "$url/v1/models" &>/dev/null; }
if ready;then echo 'port occupied' >&2;exit 1;fi
CUDA_INJECTION64_PATH="$g/count.so" MUXRT_BATCH_FILE="$g/batches" \
MUXRT_TRACE_DIR="$g/trace" MUXRT_TRACE_GRAPHS=1 \
    "$flare" --config "$g/empty.toml" run "$core/model.safetensors" \
    --publisher-keys "$pub" --trust-store "$g/trust.toml" --verify-weights \
    --deployment gb206-tp1-pool --offline --no-advertise \
    --host 127.0.0.1 --port "$port" --served-model-name reference \
    --max-concurrency 1 --mtp-draft-tokens 0 --kv-cache-limit 2048 --kv-cache-extend off \
    --prefix-cache-memory 0 --prefix-cache-disk-limit 0 --lossless-kv-compression off \
    --embedding-table-storage disk --embedding-table-cache-size 0 \
    --pool-vram 216M --pool-ram 17G >&2 &
pid=$!
for i in {1..180};do kill -0 "$pid";if ready;then break;fi;sleep 1;done
ready
cp ../reference-lengths/probe.sh "$g/probe.sh"
sed -i 's/prefills==graphs+1/prefills>graphs/;s/transfer=\$((total-bytes))/launches=$((prefills-graphs));transfer=$((total-bytes))/;s/--argjson transfer "\$transfer"/--argjson transfer "$transfer" --argjson launches "$launches"/;s/bytes:\$transfer/bytes:$transfer,launches:$launches/' "$g/probe.sh"
if [[ $7 == wide ]];then cp inputs.jq "$g/";else cp ../reference-lengths/inputs.jq "$g/";fi
TRACE_CLOCK="$g/clock" bash "$g/probe.sh" "$port" "$panel" edge \
    >"$g/responses" 3>"$g/windows"
stop
bash aggregate.sh "$g" >"$g/data"
jq -es --arg mode "$7" -f report.jq "$g/data" >&2
cat "$g/data"
