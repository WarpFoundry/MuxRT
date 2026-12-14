# Native CUDA installation and operator replacement

On 2026-12-14 the RTX 5060 Ti (driver 595.112.07, CUDA 13 libraries) ran the same packed projection on revision `55bfb268` and `6133c76d`. Both hosts used release builds with the default service and a separately built SDK example without default features. The service executable grew from 7,368,544 to 7,404,440 bytes and the SDK executable from 4,736,152 to 4,753,576 bytes. The package was 372,285 bytes with GEMV or 372,612 with the GEMM binding. System and driver libraries are separate. The first record in each file lists the runtime files and sizes, including cuBLAS and cuBLASLt.

Each fresh process used an empty artifact cache. An external Python harness used Linux Landlock to restrict execution and file reads to the native binaries, package, scratch files, system probes and required libraries. A negative control confirmed that the Python interpreter could not execute. The host and worker ran without Python, PyTorch, LibTorch, GGML, ONNX Runtime or other accelerator providers. Both hosts received the same prepared catalog for comparison. The additional local run includes Rust resolution of a relative package directory, which required an adapter on the baseline.

| Binding | Input and build | SDK first reply ms | Service first reply ms | SDK peak RSS MiB | Service peak RSS MiB |
|---|---|---:|---:|---:|---:|
| GEMV | Catalog, baseline | 349.7 | 378.2 | 509.7 | 498.8 |
| GEMV | Catalog, candidate | 386.7 | 382.5 | 509.3 | 508.8 |
| GEMV | Local, candidate | 360.8 | 410.4 | 509.7 | 511.8 |
| GEMM | Catalog, baseline | 366.9 | 382.3 | 502.4 | 491.2 |
| GEMM | Catalog, candidate | 340.3 | 377.6 | 500.9 | 500.4 |
| GEMM | Local, candidate | 389.1 | 423.3 | 495.3 | 511.7 |

Times are medians over four rounds alternating baseline and candidate order. GEMV startup was slower on the candidate in this sample. The comparison measures cold processes with warm OS caches and concurrent monitoring. It cannot establish a steady-state throughput change. Memory figures are sampled maxima across the process tree through 80 ms after the reply. RSS includes shared library mappings and can count shared pages twice. It exceeds the model's 256 MiB CPU reservation and should not be treated as a bound on total host RAM. GPU memory sampled with nvidia-smi peaked at 620 MiB with an 800 MiB reservation in both cases.

Every request returned exactly `[-5, 9.5]` for `[1, 0, 3, 0]`. Only the target's stage declaration changed between [GEMV](plain.json) and [GEMM](gemm.json). The service confirmed the selected `one-column-gemm` provider at load. The records use `cuda:0` for the device UUID and omit repeated dependency lists.

## Reproduction

Use Linux x86-64 with Landlock, util-linux setpriv with Landlock support, the NVIDIA driver, CUDA toolkit and nlohmann JSON headers. Set CUDA_HOME and BASE_BUILD to the toolkit and baseline release directory. Build both revisions with the same Cargo commands. Run the harness from the newer checkout.

```sh
cargo build --locked --release -p muxrt --bin muxrt
cargo build --locked --release -p muxrt --no-default-features --example stream_input
g++ -std=c++17 -O2 -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
  -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" src/products/muxrt/examples/native_projection/model.cpp \
  -L"$CUDA_HOME/lib64" -lcublas -lcudart -o /tmp/project
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"
python3 -m replays.integration.native_minimal /tmp/project /tmp/plain.json --baseline "$BASE_BUILD" --rounds 4
python3 -m replays.integration.native_minimal /tmp/project /tmp/gemm.json --baseline "$BASE_BUILD" --rounds 4 --staged
python3 -m replays.integration.native_batch_gpu /tmp/project /tmp/batches.json --staged
```
