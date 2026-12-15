# W8 prefill selection on RTX 5060 Ti

The rc20 Linux archive from 6d03d1db has SHA-256
`231d46846996ba4f0ea561715546d5f028fe1e2c4acaa01530243a95058c561b`.
The same [W8 checkpoint and panels](../channel/README.md),
[phase boundaries](../tiles/README.md) and [rc19 comparison](../grouped-prefill/README.md)
apply. The vLLM results reuse the frozen six-pass run on this card.
Each MuxRT release below has three uninstrumented passes with one warmup.
The first pass includes learning choices for previously unseen grid sizes.

| Engine | First token ms | Prompt tokens/s | Decode tokens/s | Wall output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| rc19 | 62.36 | 2294.07 | 85.72 | 80.17 |
| rc20 | 60.06 | 2382.12 | 85.53 | 80.28 |
| vLLM 0.35.0 | 34.52 | 4144.83 | 84.99 | 82.46 |

A two-warp block computes 32 output channels per warp. Four warps
compute 16 each, keeping the 32 × 64 output tile, 12 KiB shared memory
and low BF16 correction. The implementation also unrolls the inner
tile loop twice. The comparison measures these changes together.

All uninstrumented timing passes reproduced the archived MuxRT output.
The two 384-question panels preserved every answer, scoring 135 plain
and 168 prefixed versus 136 and 167 on vLLM. The prompt throughput
gap and plain deficit remain. FP32 versus BF16 KV and differing internal
event boundaries preclude a matched decode claim.

## Verify dispatch

A separate CUPTI 13 run captures 4,752 W8 projection launches across
one warmup and two passes of 16 prompts. Each line stores start and
end nanoseconds, grid X and Y, and threads per block. No decode kernels
or device addresses are collected. The checker verifies the expected
layer order, six initial alternating launches per site, four warps
through the remainder of the first request and stable choices for all
later requests of that size. The [summary](summary.json) reports warp
counts by grid X (input rows rounded up in groups of 32) in QKV,
attention output, gate/up and down order. These measurements establish
dispatch behavior for this worker. Instrumentation can change choices,
so the profiled process contributes no timings to the performance table.

At 65–96 rows the worker selected four warps for QKV and two for
the remaining three sites. At 129–160 rows it selected four warps
for all except down. At 161–192 rows it used four throughout.

## Replay

Use the shared artifact setup. BIN20 points to the extracted rc20 CLI,
CUPTI to the CUDA 13 CUPTI installation with include and lib directories.
Only this optional dispatch replay needs CUPTI.

```bash
T=replays/benchmarks/native_stock
python3 "$T/phase_bench.py" native "$BIN20" "$W8" rc20.json
python3 "$T/channel_bench.py" native "$BIN20" "$W8" panel.json plain.json --split --repeats 1
python3 "$T/channel_bench.py" native "$BIN20" "$W8" prefix.json quality.json --split --repeats 1
g++ -std=c++17 -O2 -fPIC -shared -I"$CUPTI/include" -I"$CUDA_HOME/include" \
  "$T/trace_prefill.cpp" -L"$CUPTI/lib" -Wl,-rpath,"$CUPTI/lib" -l:libcupti.so.13 -o trace.so
: > launches.txt
MUXRT_PROJECTION_TRACE="$PWD/launches.txt" CUDA_INJECTION64_PATH="$PWD/trace.so" \
  python3 "$T/phase_bench.py" native "$BIN20" "$W8" profiled.json --repeats 2
gzip -n {rc20,plain,quality,profiled}.json launches.txt
```

Audit the archive from the repository root with
`python3 replays/benchmarks/native_stock/check_phases.py replays/evidence/agent-mix/occupancy --candidate rc20`.

## Separate BF16 KV experiment

The [experimental patch](bf16-kv.diff) rounds cached and directly read
KV rows to BF16 and omits the low BF16 activation term in W8 prefill.
Other intermediate values and accumulation remain FP32. The two changes
were measured together.

Both one-token wall runs took about 38 ms versus 60.67 and 60.88 ms on
rc20 and 33.79 ms on the archived vLLM split run. Maximum sampled process
memory fell from 5,124 to 4,836 MiB. The scores stayed at 135 and 168.
Three plain and two prefixed first tokens changed, as did three of the
16 continuations. The plain deficit persisted. This worker is excluded
from the release and phase comparisons.

Reproduce with an absolute BIN20 path in a disposable tree. Apply the
patch only to the standalone dense worker.

```bash
work=$(mktemp -d)
git archive 6d03d1db | tar -x -C "$work"
git -C "$work" apply --unidiff-zero "$PWD/replays/evidence/agent-mix/occupancy/bf16-kv.diff"
mkdir -p "$work/bin"
cp "$BIN20" "$work/bin/muxrt"
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
python3 "$T/channel_bench.py" native "$work/bin/muxrt" "$W8" panel.json experimental-plain.json --split --repeats 1
python3 "$T/channel_bench.py" native "$work/bin/muxrt" "$W8" prefix.json experimental-quality.json --split --repeats 1
gzip -n experimental-{plain,quality}.json
```
