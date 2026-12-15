# Overlapping a long prompt with a live decode

One RTX 5060 Ti 16 GB (SM120) served Qwen3-4B. Within each precision
both engines loaded the same checkpoint files, including scales for
the external NVFP4 artifact. Neither used pruning, speculative decoding
or prefix reuse. Both used greedy sampling, BF16 KV, 16-token pages,
288 MiB of KV storage, 1,024 tokens per context and two sessions.
The two precisions have separate quality baselines. vLLM reported
BF16 head and KV dtypes in both cases and compressed-tensors quantization
only for NVFP4. The vLLM controls used the stock reduction policy.
The NVFP4 128-token timing receipt comes from a fresh process after
compiling the FlashInfer SM120 GEMM and its CUDA timing helper.

One warmup pair preceded five measured pairs. A 32-token prompt
generates 48 tokens. After 110 ms the second request submits 960
tokens and generates eight. All MuxRT timing runs matched default
vLLM within precision. In all five NVFP4 vLLM 320 trials the ongoing
stream diverged from default vLLM at token 39. We report this extra
control separately and exclude it from matched-output speedups. Each column is a median over pairs.

* Incoming TTFT includes time waiting behind the ongoing request.
* Gap measures the longest interval between consecutive tokens of the
  ongoing request. Its decode rate divides 47 by seconds from first to
  last token, including interruptions.
* Total runs from first admission until both requests finish generation.
* MuxRT uses internal service acceptance and step completion timestamps.
  The CLI returns whole answers. vLLM 0.35.0 uses AsyncLLM invocation and
  token packet receipt in Python. These boundaries differ. TTFT includes
  scheduling and cannot establish isolated prefill kernel throughput.

| Precision | Engine and policy | Incoming TTFT ms | Gap ms | Ongoing tok/s | Total ms |
|---|---|---:|---:|---:|---:|
| BF16 | vLLM default 2048 | 204.61 | 165.40 | 42.17 | 1140.77 |
| BF16 | vLLM 128 | 242.97 | 26.49 | 46.56 | 1035.29 |
| BF16 | MuxRT unsliced | 156.07 | 171.38 | 45.72 | 1050.04 |
| BF16 | MuxRT 16 ms | 367.50 | 32.39 | 45.47 | 1056.11 |
| BF16 | MuxRT mixed 128 | 207.54 | 26.20 | 50.58 | 951.19 |
| NVFP4 | vLLM default 2048 | 57.42 | 41.98 | 106.32 | 455.40 |
| NVFP4 | vLLM 128 | 112.39 | 14.11 | 113.80 | 432.27 |
| NVFP4 | vLLM 320 (output drift) | 69.28 | 15.87 | 117.37 | 420.34 |
| NVFP4 | MuxRT unsliced | 41.47 | 48.46 | 113.51 | 423.01 |
| NVFP4 | MuxRT 16 ms | 59.20 | 24.03 | 113.05 | 425.06 |
| NVFP4 | MuxRT mixed 128 | 83.94 | 11.06 | 119.77 | 401.34 |
| NVFP4 | MuxRT mixed 320 | 50.67 | 17.71 | 117.88 | 407.39 |

The caps have different scopes. vLLM limits total tokens scheduled per
step. MuxRT limits each prompt chunk and balances the chunks, producing
eight groups of 120 or three groups of 320 plus a decode token. The
mixed path trades incoming latency for shorter interruptions compared
with unsliced MuxRT. BF16 incoming latency also exceeded default vLLM
by 2.93 ms. Five repeats on one tuned workload cannot establish a
general speed advantage.

During exploratory runs on this timing panel we tried caps of 96,
128, 160, 192, 256, 320 and 480. BF16 at 320 and 480 changed the
ongoing output in all five trials. We selected 128 for shorter gaps
in BF16 and 320 for lower NVFP4 incoming latency than 128. Only the
bounded implementation and control runs are archived here.

## Quality

A separate run submitted 32 short tasks alongside 16 Chinese warehouse
lookups repeated twice. Both requests generated 64 tokens even past EOS.
The verifier scores text up to the first stop marker. MuxRT used its
per-precision mixed cap. Against vLLM at 128, both engines passed
exactly the same items. BF16 scored 28/32 short and 26/32 lookup. NVFP4 scored
24/32 and 4/32. Two already incorrect BF16 lookup answers differed
after trimming. Against that same control, full 64-token streams differed in 20/64 BF16 and
14/64 NVFP4 cases. These checks establish score parity on this panel
only. The NVFP4 checkpoint lost substantial lookup accuracy against BF16.

Default vLLM matched all 64 scored answers within each precision.
Fourteen BF16 and eight NVFP4 full streams differed before trimming.

With a 320-token step budget, vLLM scored 23/32 short and 6/32 lookup.
MuxRT solved an extra sort task but missed inventory 25 in both rounds.
This fails strict parity across all controls. Use `--require-parity` on
the checker to enforce that gate. The ordinary report lists every
missed item and the first divergent token of each timing stream.

## Reproduction

Use the b89d6671 worker for both native controls and bccf1fce for
mixed execution. Run separately for each checkpoint with the vLLM
environment configured for CUDA 13, FlashInfer and its JIT toolchain.
The checker needs the local tokenizers and reads the archived receipts
directly. The earliest timing controls store both prompt arrays.
Later runs use a digest of the full schedule, which takes precedence
over any timing prompts in the quality receipts.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
python3 "$T/check_staggered.py" "$BF" "$FP"
for slice in 0 16; do
  python3 "$T/prefill_slice.py" "$MODEL" "$OLD_BIN" "native-$slice.json" --staggered --slice-ms "$slice"
done
python3 "$T/prefill_slice.py" "$MODEL" "$BIN" timing-final.json --staggered --mixed --slice-ms 0
python3 "$T/prefill_slice.py" "$MODEL" "$BIN" quality-final.json --staggered --mixed --slice-ms 0 --quality
for cap in 0 128; do
  "$VLLM_PY" "$T/staggered_vllm.py" "$MODEL" "vllm-$cap.json" --cap "$cap"
done
"$VLLM_PY" "$T/staggered_vllm.py" "$MODEL" quality-vllm-0.json --quality
"$VLLM_PY" "$T/staggered_vllm.py" "$MODEL" quality-vllm.json --quality --cap 128
python3 "$T/prefill_slice.py" "$FP" "$BIN" timing-128.json --staggered --mixed --slice-ms 0 --chunk 128
"$VLLM_PY" "$T/staggered_vllm.py" "$FP" vllm-320.json --cap 320
"$VLLM_PY" "$T/staggered_vllm.py" "$FP" quality-vllm-320.json --quality --cap 320
```
