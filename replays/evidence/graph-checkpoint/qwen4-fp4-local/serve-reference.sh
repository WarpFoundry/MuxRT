#!/usr/bin/env bash
# One independent Flare server. Leave publisher acceptance to the CLI.
set -euo pipefail
[[ $# == 5 && $1 == --diagnostic ]] || { echo "This signed core only supports the diagnostic. Expected --diagnostic FLARE CHECKPOINT CORE_DIRECTORY PORT" >&2; exit 2; }
shift
here=$(dirname "$(realpath -e "$0")")
flare=$(realpath -e "$1")
source_dir=$(realpath -e "$2")
core=$(realpath -e "$3")
port=$4
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || { echo 'invalid port' >&2; exit 2; }
echo "2062c7111cee22c8899e34587e7bfef5368468d1fd127308f44bc6ff7f68c811  $flare" |
    sha256sum --check --strict - >&2
umask 077
session=$(mktemp -d)
trap 'find "$session" -depth -delete' EXIT
# Isolate the local user configuration, including prefix disk and remote pools.
: > "$session/config.toml"
echo "908f3fffa361d25fd6fc7fe3f9a6045148836a0b10df0a4ebc1226afe9b9ca8f  $source_dir/publisher.json" |
    sha256sum --check --strict - >&2
"$flare" --config "$session/config.toml" inspect "$core/model.safetensors" \
    --publisher-keys "$source_dir/publisher.json" --deployment gb202-tp1-pool --json --all |
    jq -e -f "$here/deployment.jq" > "$session/contract.json"
cmp "$here/deployment.json" "$session/contract.json"
"$flare" --config "$session/config.toml" run "$core/model.safetensors" \
    --publisher-keys "$source_dir/publisher.json" --trust-store "$session/trust.toml" \
    --verify-weights --deployment gb202-tp1-pool --offline --no-advertise \
    --host 127.0.0.1 --port "$port" --served-model-name reference \
    --max-concurrency 1 --mtp-draft-tokens 1 --kv-cache-limit 4096 --kv-cache-extend off \
    --prefix-cache-memory 0 --prefix-cache-disk-limit 0 --lossless-kv-compression off \
    --embedding-table-storage disk --embedding-table-cache-size 0
