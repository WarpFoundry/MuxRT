# NVFP4 activation encoding near rounding boundaries

The [RMS reference](../../../../rms-oracle/README.md) shares its encoder
with the native worker. This separate test compares the CUDA backend's
four- and eight-element lane paths with vLLM 0.35.0 on the RTX 5060 Ti.
It uses the same Qwen3-4B-NVFP4 checkpoint as the [mixed replay](../README.md).

The checkpoint has 252 input scale tensors with 125 unique values.
For each value we form groups of 16 with every nonnegative finite BF16
peak, including zero. For each of the seven E2M1 midpoints we try the
nearest BF16 value and neighbours above and below, clipping to the group
peak. We repeat with negated blocks. These synthetic inputs include
subnormal values and saturated scales. The reference is vLLM's
`scaled_fp4_quant`. A second test uses `silu_and_mul_nvfp4_quant`
on a seeded 256 by 19456 BF16 gate/up tensor with each of the 36 down
projection input scales. We initialize native outputs to inverted
reference bytes and compare logical scales only, excluding padding.

| Comparison | E2M1 codes | E4M3 scales | Differences |
|---|---:|---:|---:|
| BF16 blocks | 522240000 | 32640000 | 0 |
| SiLU and multiply | 179306496 | 11206656 | 0 |

The counts include both lane widths. These tests isolate packing on
identical inputs. They do not establish agreement of the preceding
reductions, compiled model graph or generated answers. The strict
NVFP4 gate remains open.

Run the first two commands in the CUDA 13 and vLLM environment with
the local checkpoint directory in FP. The last command checks archived
results without starting a GPU worker.

```sh
T=replays/benchmarks/native_stock
I=src/plugins/devices/cuda/native/include
nvcc -std=c++17 -O3 -arch=sm_120f --default-stream per-thread -I"$I" -I"$MUXRT_CUBLAS_ROOT/include" --shared -Xcompiler -fPIC "$T/pack_midpoints.cu" -ldl -o pack.so
python3 "$T/pack_midpoints.py" "$FP" pack.so run.json
python3 "$T/check_pack_midpoints.py"
```
