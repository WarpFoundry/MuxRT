#!/bin/bash
# Linux acceptance check for an unpacked distribution on a single idle GPU.
# Seed a dedicated empty directory first using XDG_CACHE_HOME and @default.
set -euo pipefail
app=$(realpath "${1:?expected unpacked archive}")
cache=$(realpath "${2:?expected private seeded XDG_CACHE_HOME}")
test -d "$cache/muxrt/.muxrt-cache/objects"
test -x /usr/bin/python3 && test -x /usr/bin/curl || exit 77
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset MUXRT_MODEL_PLUGINS MUXRT_MODEL_SOURCE MUXRT_CACHE MUXRT_CATALOG_TOOL MUXRT_CATALOG_ADAPTERS
export LC_ALL=C HOME=$cache TMPDIR=$cache XDG_CACHE_HOME=$cache
programs=(/usr/bin/nvidia-smi /usr/bin/awk /usr/bin/timeout /bin/sh)
allow=(setpriv --no-new-privs --landlock-access fs:execute,read-file,refer)
for p in "${programs[@]}" "$app" "$cache"; do
    allow+=(--landlock-rule "path-beneath:execute,read-file:$(realpath "$p")")
done
allow+=(--landlock-rule "path-beneath:refer:$cache")
{
    for file in "${programs[@]}" "$app/bin/muxrt" "$app"/plugins/*/worker; do
        ldd "$file" | awk '/=> \// {print $3} $1 ~ /^\// {print $1}'
    done
    ldconfig -p | awk '/x86-64/ && $1 ~ /^(libcuda.so.1|libnvidia-ml.so.1|libnvidia-gpucomp.|libnvidia-ptxjitcompiler.so.1)/{print $NF}'
} | sort -u >"$work/files"
if grep -Ei 'python|torch|onnx|ggml' "$work/files"; then exit 1; fi
while read -r p; do
    allow+=(--landlock-rule "path-beneath:execute,read-file:$(realpath "$p")")
done <"$work/files"
for p in /dev /sys /proc /etc/ld.so.cache; do
    allow+=(--landlock-rule "path-beneath:read-file:$p")
done
for program in /usr/bin/python3 /usr/bin/curl; do
    if "${allow[@]}" "$program" --version 2>"$work/deny"; then exit 1; fi
    grep -F 'Permission denied' "$work/deny"
done
printf 'Paris\n北京\n' >"$work/expected"
for run in 1 2; do
    printf '%s\n' 'What is the capital of France? Answer in one word.' '中国的首都是哪里？请只写城市名。' |
        "${allow[@]}" "$app/bin/muxrt" chat @default - 16 >"$work/chat"
    cmp "$work/expected" "$work/chat"
    find "$cache/muxrt/.muxrt-cache" -maxdepth 1 -type d | sort >"$work/dirs-$run"
done
cmp "$work/dirs-1" "$work/dirs-2"
cat "$work/chat"
