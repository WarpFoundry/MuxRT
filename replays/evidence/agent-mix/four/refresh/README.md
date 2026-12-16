# Refresh of the asynchronous four-request comparison

Host 16abda40, the default dense worker from 881fb721 and vLLM 0.35.0
ran on one RTX 5060 Ti. The [original schedule](../README.md) is
unchanged. The two orders reuse all 64 questions. Checkpoint files,
token IDs, BF16 KV, 1024-token context, four sessions, greedy selection,
no pruning, no speculative decoding and no prefix reuse match within
each precision. BF16 uses full reductions. NVFP4 uses the compressed
checkpoint and standard reduction settings. Native layouts were
projection-cache-36 (14128 MiB resident) and fp4-all (6580 MiB).

The timing boundaries here are the original native dispatch completion
and asynchronous vLLM host delivery. They include different amounts of
host work. These figures are separate from shared-client timings.

| Precision | First engine | MuxRT prefill / decode tok/s | vLLM prefill / decode tok/s | Both correct |
| --- | --- | ---: | ---: | ---: |
| BF16 | MuxRT | 6050.46 / 231.36 | 5685.52 / 186.48 | 56/64 |
| BF16 | vLLM | 6062.30 / 231.04 | 5720.79 / 186.97 | 56/64 |
| NVFP4 | MuxRT | 24593.62 / 486.23 | 21213.25 / 464.65 | 31/64 |
| NVFP4 | vLLM | 24615.96 / 484.63 | 21613.54 / 464.98 | 31/64 |

The engines succeeded on identical items in each fresh pair. Both
native runs per precision reproduced all 4096 tokens from the
[earlier installed worker](../limits/README.md). All native trials had
1008 four-way decode steps per order. The historical vLLM BF16 runs
scored 54. All those successes were retained. The original NVFP4 vLLM
run succeeded on lookup/25, lookup/29 and lookup/31. None of the four
new NVFP4 runs answered them correctly. Keep that failure visible.
The [dispatch study](../stream/split/locked/README.md) observed that
the reference success set can change when asynchronous arrivals split.
These runs do not record the reference dispatch geometry.

## Reproduction

Use a private VLLM_CACHE_ROOT per precision and the local BF, FP and
CLI paths. For each precision run the commands below in both orders,
saving the second pair under reverse/. Set MODEL to BF or FP, mode to
bf16 or nvfp4, and pass --full-reduction only to BF16 vLLM.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
python "$T/prefill_slice.py" "$MODEL" "$CLI" "$out/$mode-native.json" --four --quality-seed 408024 --slice-ms 0 --import-limits
opts=()
if [[ $mode == bf16 ]]; then opts=(--full-reduction); fi
python "$T/staggered_vllm.py" "$MODEL" "$out/$mode-vllm.json" --four --quality-seed 408024 "${opts[@]}"
root=replays/evidence/agent-mix/four/refresh
python "$T/check_four_refresh.py" "$root" "$BF" bf16
python "$T/check_four_refresh.py" "$root" "$FP" nvfp4
```

The final command returns nonzero for the three historical losses.
The audit pins worker and runtime identities to this build.
