#!/usr/bin/env bash
# Read-only. Does not launch the core or change the user's trust store.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected FLARE CHECKPOINT CORE_DIRECTORY' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
flare=$(realpath -e "$1")
checkpoint=$(realpath -e "$2")
core=$(realpath -e "$3")
(cd "$checkpoint" && echo '908f3fffa361d25fd6fc7fe3f9a6045148836a0b10df0a4ebc1226afe9b9ca8f  publisher.json' |
    sha256sum --strict --check - >&2)
(cd "$core" && sha256sum --strict --check "$here/flare.sha256" >&2)
"$flare" inspect "$core/model.safetensors" --publisher-keys "$checkpoint/publisher.json" \
    --deployment gb202-tp1-pool --json --all | jq -e -f "$here/deployment.jq"
