#!/usr/bin/env bash
# Run one frozen build across the local suite. Keep the candidate and prior results separate.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
host=$(realpath -e "$1")
client=$(realpath -e "$2")
models=$(realpath -e "$3")
ref=$(realpath -e "$4")
questions=$(realpath -e "$5")
original=$(realpath -e "$6")
mkdir "$7"
out=$(realpath "$7")
shift 7
work=$(mktemp -d)
monitor=
stop_monitor(){
    if [[ -n $monitor ]]; then
        kill "$monitor" || :
        wait "$monitor" || :
        monitor=
    fi
}
trap 'stop_monitor; find "$work" -depth -delete' EXIT
for name in "$@"; do
    [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]]
    dir="$out/$name"
    bash "$here/check-matrix.sh" "$host" "$client" "$models/$name" "$ref" "$questions" "$original" "$dir"
    caps=(1024)
    case $name in
        Qwen3-0.6B|Qwen3-4B|SmolLM2-1.7B-Instruct) caps+=(4096);;
        Qwen3.5-*) caps+=(2048 4096);;
    esac
    for cap in "${caps[@]}";do
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits -lms 50 >"$work/usage" &
        monitor=$!
        TMPDIR="$work" bash "$here/check-context.sh" "$host" "$models/$name" "$ref" "$cap" >"$work/context"
        stop_monitor
        mib=$(awk -F', ' -v path="$work/" 'index($2,path)==1 && $2~/\/worker$/ && $3+0>p{p=$3+0}END{if(!p)exit 1; print p}' "$work/usage")
        jq --argjson mib "$mib" '.worker_sample_max_mib=$mib' "$work/context" >"$dir/context-$cap.json"
    done
done
