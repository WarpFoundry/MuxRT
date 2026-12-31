#!/usr/bin/env bash
# Diagnostic comparison only. Both services are restarted for every arm.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
e=$(dirname "$here")
g=$(realpath -e "${1:?prepared test directory}")
fl=$(realpath -e "${2:?reference configuration directory}")
: "${FLARE:?local binary}" "${CORE:?local GB206 directory}" "${PUBLIC:?publisher file}" "${MODEL:?original checkpoint}"
client="$g/target/release/q4-speed"
host="$g/target/release/muxrt"
export MUXRT_CACHE="$g/cache" MUXRT_MODEL_PLUGINS="$g/plugins"
[[ ! -e "$g/pairs" && ! -e "$g/device" && ! -e "$g/trust" ]]
[[ -f "$fl/blank.toml" && ! -s "$fl/blank.toml" && -f "$fl/session-trust.toml" ]]
test -x "$g/resources" && test -f "$g/trace.so" || exit 1
case ${3:-fanout} in
    fanout) manifest="$e/matrix-fanout/binaries.sha256";;
    promotion) manifest="$e/mapped-promotion/binaries.sha256";;
    *) echo "expected fanout or promotion" >&2;exit 2;;
esac
(cd "$g"; tail -4 "$manifest"|sha256sum --check --strict -)
echo "$(awk '$2=="flare"{print $1}' "$e/gb206-replay/binaries.sha256")  $FLARE"|sha256sum --check --strict -
"$FLARE" --config "$fl/blank.toml" inspect "$CORE/model.safetensors" --publisher-keys "$PUBLIC" --json --all |
    jq -es -f "$e/flare-local/preflight.jq" |cmp - "$e/gb206-replay/preflight.json"
verify_input(){ bash "$e/verify-input.sh" "$MODEL" |cmp - "$e/first-mix/verified.txt"; }
verify_input
unset CUDA_INJECTION64_PATH MUXRT_TRACE_MEMORY MUXRT_TRACE_DIR
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
cp "$fl/session-trust.toml" "$g/trust"
pid=
trap 'if [[ -n "$pid" ]];then kill -TERM "$pid" 2>/dev/null || true;wait "$pid" || true;fi;rm -f "$g/trust"' EXIT
arm(){
  local round=$1 side=$2 out="$dir/$index"
  date '+%T'; echo "$dir $index $side $round"
  mkdir "$out"
  local trace=()
  if [[ $mode == device ]];then trace=(CUDA_INJECTION64_PATH="$g/trace.so" MUXRT_TRACE_MEMORY=1 MUXRT_TRACE_DIR="$out");fi
  if [[ $side == muxrt ]];then
    env "${trace[@]}" "$client" muxrt "$round" "$host" "$g/deploy" >"$out/rows" 2>"$out/log" &
  else
    if curl -sS --noproxy '*' --max-time 1 http://127.0.0.1:18873/v1/models >/dev/null 2>&1;then return 1;fi
    env "${trace[@]}" "$FLARE" --config "$fl/blank.toml" run "$CORE/model.safetensors" --publisher-keys "$PUBLIC" --trust-store "$g/trust" --verify-weights --deployment gb206-tp1-pool --offline --no-advertise --host 127.0.0.1 --port 18873 --served-model-name reference --max-concurrency 1 --mtp-draft-tokens 0 --kv-cache-limit 2048 --kv-cache-extend off --prefix-cache-memory 0 --prefix-cache-disk-limit 0 --lossless-kv-compression off --embedding-table-storage disk --embedding-table-cache-size 0 >"$out/log" 2>&1 &
  fi
  pid=$!
  "$g/resources" "$pid" "$gpu" >"$out/resources" &
  local observer=$!
  if [[ $side == muxrt ]];then
    wait "$pid"
  else
    local deadline=$((SECONDS+300))
    until curl --noproxy '*' -sf --max-time 2 http://127.0.0.1:18873/v1/models >"$out/model";do
        kill -0 "$pid"; ((SECONDS < deadline)) || return 1; sleep 1
    done
    "$client" local-flare "$round" 18873 >"$out/rows" 2>"$out/snapshot"
    kill -INT "$pid"
    wait "$pid" || test $? = 130
  fi
  pid=
  wait "$observer"
  test "$(wc -l <"$out/rows")" -eq 9
  cat "$out/rows" >>"$dir/rows"
  if [[ $mode == device ]];then
    local file
    file=$(find "$out" -name '*.tsv' -printf '%s %p\n' | sort -nr | sed -n '1s/^[0-9]* //p')
    test -s "$file";printf '%s\t%s\n' "$out/rows" "$file" >>"$dir/order"
  fi
  index=$((index+1))
}
for mode in pairs device;do
  dir="$g/$mode";mkdir "$dir";index=0
  for round in 0 1 2 3 4;do
    if ((round%2));then arm "$round" flare;arm "$round" muxrt;else arm "$round" muxrt;arm "$round" flare;fi
  done
  "$client" local-report "$dir/rows" >"$dir/report.json"
  if [[ $mode == device ]];then "$client" local-device-report "$dir/order" >"$dir/prefill.json";fi
done
date +%T
verify_input
