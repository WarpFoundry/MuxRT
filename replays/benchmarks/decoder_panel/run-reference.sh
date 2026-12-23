#!/usr/bin/env bash
# Isolated reference capture. Only use a trusted launcher which execs flare.
set -euo pipefail
[[ $# == 6 && ($1 == 2 || $1 == 4) ]] || {
    echo 'expected 2|4 CHECKPOINT CORE LAUNCHER QUESTIONS NEW_DIR' >&2
    exit 2
}
size=$1
src=$(realpath -e "$2")
core=$(realpath -e "$3")
launcher=$(realpath -e "$4")
questions=$(realpath -e "$5")
mkdir -- "$6"
dir=$(realpath -e "$6")
here=$(dirname "$(realpath -e "$0")")
base=$(realpath "$here/../../evidence/graph-checkpoint")
ref=$base/hyperflare-bf16/direct-2b-4b
work=$(mktemp -d)
source "$here/peer-session.sh"
trap 'stop_peer; find "$work" -depth -delete' EXIT
export CUDA_CACHE_PATH="$work/cuda"
port=18789
graph=direct
cd "$work"
bash "$ref/prepare-client.sh" "$work"
ln -s "$questions" questions.json
ln -s "$base/hyperflare-baseline/samples.json" samples.json
sha256sum --quiet -c "$ref/panels.sha256"
(cd "$src"; sha256sum --quiet -c "$ref/checkpoint$size.sha256")
grep '  ./weights/' "$ref/core$size.sha256" >weights
(cd "$core"; sha256sum --quiet -c -) <weights
go build -o solo solo.go
start_peer
peer_identity "$owned_peer" | cmp - "$dir/peer.identity"
grep '  flare$' "$ref/versions.sha256" | sed 's/  flare$/  peer/' | cmp - <(head -1 "$dir/peer.identity")
# Verify the running process uses the checked core, not just the same binary.
jq -eRs --arg core "$core" '
    split("\u0000") as $a | $a[1]=="run" and $a[2]==$core and
    ($a|index("--verify-weights")!=null and index("--no-scheduler-cost-cache")!=null)
' <"/proc/$owned_peer/cmdline" >/dev/null
./solo peer - - "$src/tokenizer.json" samples.json questions.json >result
peer_identity "$owned_peer" | cmp - "$dir/peer.identity"
stop_peer
jq -es -f "$here/validate-sequential.jq" "$ref/local$size.json" result >"$dir/drift.json"
cp weights "$dir/weights.sha256"
mv result "$dir/peer$size.json"
