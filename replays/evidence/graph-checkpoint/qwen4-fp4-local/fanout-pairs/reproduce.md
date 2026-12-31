# Reproducing the two memory limits

Use Linux on one RTX 5060 Ti, the nine original shards, CUDA 13 with CUPTI, and the [same GB206 preparation](../gb206-replay/). Use the [74e0e9ff](https://github.com/WarpFoundry/MuxRT/commit/74e0e9ff) source tree to build the host and worker. The replay scripts are in this directory. The reference runs separately on loopback port 18873. It needs the Flare executable, the GB206 deployment directory, its public publisher file and an isolated configuration directory with an empty blank.toml and previously reviewed session-trust.toml. Retain the private configuration locally. Inspect the publisher before establishing trust.

From the repository root, set MODEL, CORE, PUBLIC, FLARE, FLARE_CONFIG, CUPTI_INCLUDE, CUPTI_LIB and CUDA_HOME. Use a scratch directory with space for the builds and both sets of traces. Keep the original checkpoint accessible for the lifetime of each deployment.

```bash
set -euo pipefail
export MODEL CORE PUBLIC FLARE
g=$(mktemp -d)
mm=extensions/mixed-moe
p=replays/benchmarks/decoder_panel/q4-speed
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
scripts=$e/fanout-pairs
export MUXRT_CACHE="$g/cache" MUXRT_MODEL_PLUGINS="$g/plugins" CARGO_TARGET_DIR="$g/target"
bash "$e/verify-input.sh" "$MODEL" |cmp - "$e/first-mix/verified.txt"
cargo build --release --locked -p muxrt --features decoder-chat --bin muxrt
cargo build --release --locked --manifest-path "$p/Cargo.toml"
bash "$mm/build.sh" --uniform-matrix "$g/plugins" "$e/pinned-preload/plan.json"
bash "$mm/check-plan.sh" "$g/plugins" "$MODEL"
"$g/target/release/muxrt" import "$MODEL" "$g/deploy" --context-tokens 2048 --max-sessions 1
c++ -std=c++17 -O2 -Isrc/plugins/devices/cuda/native/include "$p/resources.cpp" -ldl -o "$g/resources"
c++ -O2 -shared -fPIC -I"$CUDA_HOME/include" -I"$CUPTI_INCLUDE" \
    replays/benchmarks/native_stock/kernel_trace.cpp "$CUPTI_LIB/libcupti.so.13" \
    -Wl,-rpath,"$CUPTI_LIB" -o "$g/trace.so"
for limit in 20 22;do
    dir="$g/run-$limit"
    mkdir "$dir"
    for file in target plugins deploy resources trace.so cache;do
        ln -s "$g/$file" "$dir/$file"
    done
    systemd-run --user --scope --quiet -p MemoryMax="${limit}G" -p MemorySwapMax=0 \
        bash "$scripts/run.sh" "$dir" "$FLARE_CONFIG"
    bash "$scripts/archive.sh" "$dir" "$g/result-$limit"
    bash "$scripts/activity.sh" "$g/result-$limit/device" >"$g/result-$limit/activity.tsv"
    bash "$scripts/routes.sh" "$g/result-$limit/device" >"$g/result-$limit/routes.tsv"
    bash "$scripts/check.sh" "$g/target/release/q4-speed" "$g/result-$limit"
done
```

The capture script checks pinned executable digests for this experiment. Compiler and installation paths can affect the hashes. Reproduce the original build for an exact replay. Keep different binaries in a separate experiment. Inspect the per-launch startup records for actual pool sizes. Flare allocates host memory dynamically. The memory limit does not guarantee an exact pool size.

Use the original MuxRT installed output as a regression oracle only for MuxRT. The archive checker replays all client and GPU reports, checks the service samples against the pinned reference profile and matches resource samples to each measured interval. GPU UUIDs become GPU-0 in the archive. Model permission creation times and generated permission IDs are omitted. The check keeps every emitted token and score. For the raw service latency ranges run `gzip -dc RESULT/pairs/jsonl.gz |jq -s -f summary.jq` from this directory.
