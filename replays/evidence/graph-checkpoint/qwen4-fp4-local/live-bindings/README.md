# GB206 graph arguments at launch

Across 49 local Flare requests the driver submitted 52 routed prefill
graphs and 735 decode graphs. These account for 33,507 gather/fused
pairs. The three inspected functions in each graph matched the
[static operand audit](../gb206-replay/operands.md) byte for byte at
construction, including the weight descriptors and the separate
activation staging destinations. One 128-token request used the 256
graph. [Repeated inputs](../reference-lengths/) also varied within
one graph.

The observer matches the exact function name, kernel ordinal and all
argument bytes at successful node creation. It links the resulting
executable handle to successful submissions. An empty graph label
covers the five auxiliary graphs with zero inspected nodes. Only their
node counts are checked. The trace records no device addresses or
prompt contents. Run `bash check.sh` to verify the complete event
sequence and usage against the archived catalog and report.

The original reciprocal check still fails on all 30,720 activation
scales. No activation staging pointer appears directly in the fused
arguments. This cannot exclude indirect loads, prove internal arithmetic
or establish precision equivalence. Submission counts are inferred from
the instantiated graphs. No timing from this instrumented run qualifies
for comparison.

## Local reproduction

Use only the [verified GB206 deployment](../gb206-replay/) and its
pinned runtime. The callback reads host argument buffers with the ABI
and sizes of this exact artifact. Never preload into unrelated processes.
Set CUDA_HOME, CUPTI_ROOT (CUDA 13 include and lib directories) and
CPATH for nlohmann/json. From the repo root, set D to this directory
and OUT to a fresh absolute temporary directory.

```bash
bash "$D/build.sh" "$OUT"
"$OUT/control" "$manifest" "$graphs"
export MUXRT_BIND_MANIFEST="$manifest" MUXRT_BIND_GRAPHS="$graphs"
export MUXRT_BIND_LOG="$OUT/observed"
CUDA_INJECTION64_PATH="$OUT/bind.so" "$flare" --config "$config" run "$manifest" \
  --publisher-keys "$pub" --trust-store "$trust" --verify-weights \
  --deployment gb206-tp1-pool --offline --no-advertise --host 127.0.0.1 \
  --port 18873 --served-model-name reference --max-concurrency 1 \
  --mtp-draft-tokens 0 --kv-cache-limit 2048 --kv-cache-extend off \
  --prefix-cache-memory 0 --prefix-cache-disk-limit 0 --lossless-kv-compression off \
  --embedding-table-storage disk --embedding-table-cache-size 0
```

The host control accepts ten intact routed graphs and rejects all ten
after replacing the first fused argument 10 pointer with gather output
8 in private copies. In a separate shell run the Rust q4-speed client
on the same server, followed by four synthetic boundary requests.

```bash
for i in {0..4}; do
  "$client" local-flare "$i" 18873 | jq -ec '.result.usage'
done
for n in 129 257 513 1025;do jq -nc --argjson n "$n" '{model:"reference",prompt:[range($n)|(.%97)+16],max_tokens:16,stream:false,ignore_eos:true,seed:0,temperature:1,top_k:1,top_p:1}' |curl -q --noproxy '*' -fsS --max-time 60 -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:18873/v1/completions|jq -ec .usage;done
```

Stop the service and compare both runs of verify-input.sh on the
original checkpoint before and after capture. To check a fresh trace
use `jq -es --slurpfile usage usage.jsonl --slurpfile catalog ../gb206-replay/graph-operands.json -f check.jq observed`
from this directory. Graph selection can vary across runs.
