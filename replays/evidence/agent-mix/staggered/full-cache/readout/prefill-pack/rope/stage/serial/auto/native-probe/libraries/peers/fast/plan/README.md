# Ordered two-row BF16 decode in the CUDA plugin

The native Qwen3-4B plan uses the [tested reduction orders](../README.md)
for full BF16 reductions on SM120 when all gate/up layers have a
resident cache. It uses a 128-thread block for four down rows and
unrolls eight steps of the cached gate loop. The two projections need
no extra workspace. The plan checks the original width and first
sequence length before terminal compaction. An independent one-token
row must occupy each side. Full prompt products and NVFP4 use their
previous implementations.

## Paired length panel

Each row covers 32 requests with 64 greedy tokens per request, against
the same solo checkpoint in each precision. See the [parent
protocol](../../README.md) for dispatch checks, lengths and timing.
The native run uses the math-preview CLI with the new worker. The
separate control uses the earlier cached probe and calls the worker
twice within a mixed dispatch when exactly one side has a single row.
Both requests still share the scheduler dispatch. This control changes
the model execution strategy, not the arrival settings. It uses the
previous block and unroll configuration, so the timing comparison with
native also includes those kernel launch differences.

| Precision | Scheduling | Worker | Different sequences | Paired interval (ms) |
|---|---|---|---:|---:|
| BF16 | Default | Previous release | 11 | 19.066 |
| BF16 | Default | Native | 0 | 18.979 |
| BF16 | Mixed | Native | 1 | 18.981 |
| BF16 | Mixed | Separate | 0 | 19.247 |
| NVFP4 | Default | Native | 0 | 8.129 |
| NVFP4 | Mixed | Native | 1 | 8.136 |
| NVFP4 | Mixed | Separate | 0 | 8.146 |

The default BF16 interval changed by less than 0.5% in a single run.
The evidence supports token agreement on this panel. It cannot establish
a general throughput gain over the previous release or agreement on
other hardware. Native mixed differences were at generated indices
14 and 50 for the 32-token BF16 and 255-token NVFP4 prompts.

## Separate staggered timing fixture

These are medians over five pairs, using the unchanged full-reduction
BF16 and standard NVFP4 vLLM 0.35.0 controls on the RTX 5060 Ti.
Phase boundaries include different host costs. Only this timing fixture
is used to compare the following rates in tokens per second.

| Precision | Engine | Incoming prefill | Ongoing decode | Timing tokens matched vLLM |
|---|---|---:|---:|---|
| BF16 | vLLM | 4654.39 | 42.19 | Reference |
| BF16 | Native | 5181.93 | 48.04 | Yes |
| BF16 | Separate | 3842.09 | 44.93 | No |
| NVFP4 | vLLM | 16718.04 | 106.32 | Reference |
| NVFP4 | Native | 19666.09 | 118.14 | Yes |
| NVFP4 | Separate | 14031.60 | 112.40 | Yes |

Separating the mixed dispatch gave up the incoming throughput gain in
both precisions. It remains a diagnostic.

## Quality and archive verification

BF16 scored 54/64 on each mixed panel, matching the full-reduction
vLLM control and the previous release through the first stop on every
request. The original and independent panels had 15 and 16 streams
that differed from vLLM only after a shared stop. The earlier MuxRT
worker still retains independent lookup/9 where this worker fails.
These BF16 runs do not resolve the separate NVFP4 retention misses.

The standalone GPU comparison matched 655,360 down and 4,980,736
gate/up BF16 results. The CPU reference also checked both lane counts
and cached weights including exceptional tiles. The dual-preview
archive passed the CUDA 13 smoke test and both offline recipe checks.
The archived benchmark worker and packaged worker differ in four
characters of a compiler temporary filename in the ELF string table.
Their build IDs match and both objcopy -O binary images have SHA-256
`bf997d363073afa7938d75cdce5e5fce92096fc258502b68ec15043a9977b8b3`.

## Replay

Use the parent environment. BIN is the original math-preview CLI. The
separate control was built against the 8b07fbea model sources using the
probe script in this directory's commit. Rebuilding that probe against
new sources disables the production route for the experiment but can
change the binary digest. The checker uses archived data and pins the
original worker digests.

```bash
T=replays/benchmarks/native_stock
d=$(mktemp -d)
mkdir -p "$d/native/bin" "$d/native/holdout"
cp "$BIN" "$d/native/bin/muxrt"
sh extensions/dense-cuda/build.sh "$d/native/plugins"
python3 "$T/peer_separate.py" "$BIN" "$d/separate"
for arm in separate native; do
    for mode in bf16 nvfp4; do
        model="$BF"
        if [ "$mode" = nvfp4 ]; then model="$FP"; fi
        cli="$d/$arm/bin/muxrt"
        if [ "$arm" = native ]; then
            mkdir -p "$d/$arm/default"
            python3 "$T/prefill_slice.py" "$model" "$cli" "$d/$arm/default/$mode.json" --peers --slice-ms 0
        fi
        python3 "$T/prefill_slice.py" "$model" "$cli" "$d/$arm/$mode.json" --peers --mixed --slice-ms 0
        python3 "$T/prefill_slice.py" "$model" "$cli" "$d/$arm/$mode-timing-final.json" --staggered --mixed --slice-ms 0
    done
done
for panel in quality holdout; do
    out="$d/native"
    if [ "$panel" = holdout ]; then out="$out/holdout"; fi
    python3 "$T/prefill_slice.py" "$BF" "$cli" "$out/bf16-quality-final.json" --staggered --mixed --slice-ms 0 "--$panel"
done
flags=(-std=c++17 -O3 -arch=sm_120f --default-stream per-thread -Isrc/plugins/devices/cuda/native/include)
"$CUDA_HOME/bin/nvcc" "${flags[@]}" -DTEST_NATIVE_DUAL -I"$MUXRT_CUBLAS_ROOT/include" "$T/peer_fast.cu" -ldl -o "$d/dual"
"$CUDA_HOME/bin/nvcc" "${flags[@]}" -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include extensions/dense-cuda/tests/projection.cu -o "$d/projection"
"$d/dual"
"$d/projection"
python3 "$T/check_dual_plan.py" "$BF" "$FP"
```

The last command fails on default token changes, a mixed timing
regression, a mixed peer mismatch or a lost quality answer. It checks
the separate worker as a control and reports its timing separately.
