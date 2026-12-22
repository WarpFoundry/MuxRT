#!/bin/sh
# No GPU or network needed. Exercise the actual installed plugin inspector.
set -eu
name=muxrt-${1:?expected version}-linux-x86_64
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(cd dist && sha256sum -c "$name.tar.gz.sha256")
tar -xzf "dist/$name.tar.gz" -C "$work"
sh src/plugins/devices/cuda/native/tests/probe.sh "$work/$name/bin/muxrt-cuda-probe"
(
    cd "$work"
    unset MUXRT_MODEL_PLUGINS
    export XDG_CACHE_HOME="$work/cache"
    if find "$name" \( -name '*.py' -o -name '*.pyc' -o -name '*.safetensors' \) | grep .; then exit 1; fi
    test -x "$name/bin/muxrt-cuda-probe"
    if [ "${MUXRT_REQUIRE_NVFP4:-0}" = 1 ]; then
        "$name/plugins/qk-norm/worker" --build-capabilities |
            jq -e '.bf16_gemm == true and .nvfp4 == true and .sm120_tiles == true'
        jq -e '.bf16_reduction == "auto"' "$name/plugins/qk-norm/plugin.json"
    fi
    test "$("$name/bin/muxrt" --version)" = "MuxRT $1"
    "$name/bin/muxrt" chat --help | grep -F 'muxrt chat MODEL'
    "$name/bin/muxrt" stream --help | grep -F 'stream CATALOG [PLAN] [--reuse]'
    if "$name/bin/muxrt" stream missing --bad 2>error; then exit 1; fi
    grep -q 'stream CATALOG' error
    for recipe in qwen3-4b-bf16 qwen3-4b-nvfp4; do
        jq -e '(.sources.default | test("^https://huggingface[.]co/[^/]+/[^/]+/resolve/[a-f0-9]{40}/$"))
            and .files["config.json"] and .files["tokenizer.json"]
            and (all(.files[]; test("^[a-f0-9]{64}$")))' "$name/plugins/recipes/$recipe.json" >/dev/null
    done
    for file in "$name"/bin/muxrt "$name"/plugins/*/worker; do
        deps=$(ldd "$file")
        if echo "$deps" | grep -Ei 'not found|libpython|libtorch|libcudart|libcublas'; then exit 1; fi
    done
    for profile in qk-norm plain hybrid gated-blocks omni ddpm sd15 whisper; do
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
    # Large local data may be referenced. An old catalog must reject a
    # same-size overwrite even when the previous view still exists.
    truncate -s 16777216 input.bin
    digest=$(sha256sum input.bin | cut -d' ' -f1)
    jq --arg sha "$digest" '.plans[0].release["input.bin"].sha256=$sha' catalog.json >large.json
    export MUXRT_LOCAL_STORAGE=reference
    "$name/bin/muxrt" prepare large.json | jq -e '.[0].after=="installed"'
    test -L "$MUXRT_CACHE"/ref-*/input.bin
    test ! -e "$MUXRT_CACHE/objects/$digest-r"
    printf x | dd of=input.bin conv=notrunc status=none
    if "$name/bin/muxrt" prepare large.json 2>log; then exit 1; fi
    grep -F 'artifact digest mismatch' log
    unset MUXRT_LOCAL_STORAGE MUXRT_CACHE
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
