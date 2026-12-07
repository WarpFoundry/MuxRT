// A CUDA stage provider: y[i] = x[i] * k on device memory received through DLPack.
#include <tvm/ffi/function.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace ffi = tvm::ffi;

__global__ void scale_kernel(const float* x, float* y, int64_t n, float k) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = x[i] * k;
}

void gpu_scale(ffi::TensorView x, ffi::TensorView y, double k) {
  if (x.device().device_type != kDLCUDA || y.device().device_type != kDLCUDA)
    TVM_FFI_THROW(ValueError) << "gpu_scale needs CUDA tensors";
  if (x.device().device_id != y.device().device_id) TVM_FFI_THROW(ValueError) << "tensors are on different GPUs";
  if (x.numel() != y.numel()) TVM_FFI_THROW(ValueError) << "size mismatch";
  int64_t n = x.numel();
  // Run on the stream the framework made current for this device so ordering with its own work holds.
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, x.device().device_id));
  scale_kernel<<<(n + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(x.data_ptr()),
                                                    static_cast<float*>(y.data_ptr()), n, static_cast<float>(k));
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
    TVM_FFI_THROW(RuntimeError) << "kernel launch failed: " << cudaGetErrorString(e);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gpu_scale, gpu_scale);
