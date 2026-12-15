#!/bin/sh
# No GPU or network needed. Exercise the actual installed plugin inspector.
set -eu
name=muxrt-${1:?expected version}-linux-x86_64
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(cd dist && sha256sum -c "$name.tar.gz.sha256")
tar -xzf "dist/$name.tar.gz" -C "$work"
(
    cd "$work"
    unset MUXRT_MODEL_PLUGINS
    export XDG_CACHE_HOME="$work/cache"
    if find "$name" \( -name '*.py' -o -name '*.pyc' -o -name '*.safetensors' \) | grep .; then exit 1; fi
    test "$("$name/bin/muxrt" --version)" = "MuxRT $1"
    "$name/bin/muxrt" chat --help | grep -F 'muxrt chat MODEL'
    for file in "$name"/bin/muxrt "$name"/plugins/*/worker; do
        deps=$(ldd "$file")
        if echo "$deps" | grep -Ei 'not found|libpython|libtorch|libcudart|libcublas'; then exit 1; fi
    done
    for profile in qk-norm plain omni ddpm sd15 whisper; do
        test -x "$name/plugins/$profile/worker"
        test -s "$name/plugins/$profile/plugin.json"
    done
    # Staging a resolved plan needs neither its worker nor a GPU.
    printf 'fixture' >input.bin
    digest=$(sha256sum input.bin | cut -d' ' -f1)
    jq -n --arg sha "$digest" '{
      version:1,devices:{},plugins:{w:{program:"never-run"}},
      plans:[{id:"p",model:"m",plugin:"w",tasks:[],compute:["cpu:0"],
        resident_mib:{},session_mib:{},work_mib:{},
        release:{"input.bin":{source:"input.bin",sha256:$sha}}}]
    }' >catalog.json
    export MUXRT_CACHE="$work/objects-test"
    if "$name/bin/muxrt" prepare catalog.json p unknown; then exit 1; fi
    test ! -e "$MUXRT_CACHE"
    "$name/bin/muxrt" prepare catalog.json p | jq -e '.[0].before=="local" and .[0].after=="installed"'
    rm input.bin
    "$name/bin/muxrt" prepare catalog.json | jq -e '.[0].before=="installed" and .[0].after=="installed"'
    unset MUXRT_CACHE
    mkdir checkpoint
    for p in "$name"/plugins/*/plugin.json; do
        jq '.matches // {architectures:[.architecture],model_type,hidden_size:0}' "$p" >checkpoint/config.json
        if "$name/bin/muxrt" import checkpoint prepared 2>log; then exit 1; fi
        grep -F 'model plugin rejected checkpoint' log
        test ! -e prepared
    done
    mv "$name/plugins/plain" removed
    jq '{architectures:[.architecture],model_type}' removed/plugin.json >checkpoint/config.json
    if "$name/bin/muxrt" import checkpoint prepared 2>log; then exit 1; fi
    grep -F 'no installed native plugin' log
)
