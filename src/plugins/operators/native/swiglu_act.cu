// Fused SwiGLU activation, out = silu(gate) * up, as a tvm-ffi stage provider.
//
// The two projections stay in the framework's GEMM. This operator replaces the elementwise tail,
// which the framework runs as two kernels and a temporary. Rounding follows the framework
// (silu rounded to the tensor dtype, then multiplied), so results are bit-identical.
//
// `swiglu_fused(gate_up, out)`: gate_up is [..., 2*I] with gate in the first half, out is [..., I].
// `swiglu_pair(gate, up, out)`: three separate [..., I] tensors.
#include <tvm/ffi/function.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace ffi = tvm::ffi;

namespace {

template <typename T> __device__ __forceinline__ float to_f(T v);
template <> __device__ __forceinline__ float to_f<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T> __device__ __forceinline__ T from_f(float v);
template <> __device__ __forceinline__ float from_f<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_f<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T> __device__ __forceinline__ T act(T g, T u) {
  float x = to_f(g);
  T s = from_f<T>(x / (1.0f + expf(-x)));  // silu, rounded to the tensor dtype like the framework
  return from_f<T>(to_f(s) * to_f(u));
}

// One 16-byte vector is 16/sizeof(T) elements. Rows are a grid axis, so there is no per-element
// division. The scalar tail handles inter sizes or pointers that do not allow vector access.
template <typename T> struct Vec { static constexpr int n = 16 / sizeof(T); };

template <typename T>
__global__ void fused_kernel(const T* gu, T* out, int64_t inter, bool vec) {
  const T* g = gu + blockIdx.y * 2 * inter;
  const T* u = g + inter;
  T* o = out + blockIdx.y * inter;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  int64_t start = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  constexpr int V = Vec<T>::n;
  int64_t done = 0;
  if (vec) {
    int64_t groups = inter / V;
    for (int64_t i = start; i < groups; i += stride) {
      uint4 gv = reinterpret_cast<const uint4*>(g)[i];
      uint4 uv = reinterpret_cast<const uint4*>(u)[i];
      uint4 ov;
      const T* gp = reinterpret_cast<const T*>(&gv);
      const T* up = reinterpret_cast<const T*>(&uv);
      T* op = reinterpret_cast<T*>(&ov);
#pragma unroll
      for (int k = 0; k < V; ++k) op[k] = act<T>(gp[k], up[k]);
      reinterpret_cast<uint4*>(o)[i] = ov;
    }
    done = (inter / V) * V;
  }
  for (int64_t i = done + start; i < inter; i += stride) o[i] = act<T>(g[i], u[i]);
}

template <typename T>
__global__ void pair_kernel(const T* g, const T* u, T* out, int64_t n, bool vec) {
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  int64_t start = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  constexpr int V = Vec<T>::n;
  int64_t done = 0;
  if (vec) {
    int64_t groups = n / V;
    for (int64_t i = start; i < groups; i += stride) {
      uint4 gv = reinterpret_cast<const uint4*>(g)[i];
      uint4 uv = reinterpret_cast<const uint4*>(u)[i];
      uint4 ov;
      const T* gp = reinterpret_cast<const T*>(&gv);
      const T* up = reinterpret_cast<const T*>(&uv);
      T* op = reinterpret_cast<T*>(&ov);
#pragma unroll
      for (int k = 0; k < V; ++k) op[k] = act<T>(gp[k], up[k]);
      reinterpret_cast<uint4*>(out)[i] = ov;
    }
    done = (n / V) * V;
  }
  for (int64_t i = done + start; i < n; i += stride) out[i] = act<T>(g[i], u[i]);
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

void check(const ffi::TensorView& t, const char* name) {
  if (t.device().device_type != kDLCUDA) TVM_FFI_THROW(ValueError) << name << " must be a CUDA tensor";
  if (!t.IsContiguous()) TVM_FFI_THROW(ValueError) << name << " must be contiguous";
}

void same_device(const ffi::TensorView& a, const ffi::TensorView& b) {
  if (a.device().device_id != b.device().device_id) TVM_FFI_THROW(ValueError) << "tensors are on different GPUs";
  if (a.dtype() != b.dtype()) TVM_FFI_THROW(ValueError) << "tensors differ in dtype";
}

cudaStream_t stream_of(const ffi::TensorView& t) {
  return static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, t.device().device_id));
}

int blocks(int64_t n) {
  int64_t b = (n + 255) / 256;
  return static_cast<int>(b > 65535 ? 65535 : (b < 1 ? 1 : b));
}

template <typename F> void by_dtype(DLDataType d, F&& run) {
  if (d.lanes != 1) TVM_FFI_THROW(ValueError) << "vector dtypes are not supported";
  if (d.code == kDLBfloat && d.bits == 16) run(__nv_bfloat16{});
  else if (d.code == kDLFloat && d.bits == 16) run(__half{});
  else if (d.code == kDLFloat && d.bits == 32) run(float{});
  else TVM_FFI_THROW(ValueError) << "swiglu supports bfloat16, float16 and float32";
}

void launch_check() {
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
    TVM_FFI_THROW(RuntimeError) << "kernel launch failed: " << cudaGetErrorString(e);
}

void swiglu_fused(ffi::TensorView gate_up, ffi::TensorView out) {
  check(gate_up, "gate_up"); check(out, "out"); same_device(gate_up, out);
  int nd = gate_up.ndim();
  if (nd < 1 || out.ndim() != nd) TVM_FFI_THROW(ValueError) << "rank mismatch";
  int64_t inter = out.shape()[nd - 1];
  if (gate_up.shape()[nd - 1] != 2 * inter) TVM_FFI_THROW(ValueError) << "gate_up last dim must be twice out's";
  for (int i = 0; i + 1 < nd; ++i)
    if (gate_up.shape()[i] != out.shape()[i]) TVM_FFI_THROW(ValueError) << "leading dims differ";
  if (out.numel() == 0) return;
  int64_t rows = out.numel() / inter;
  if (rows > 65535) TVM_FFI_THROW(ValueError) << "more than 65535 rows; split the batch";
  cudaStream_t s = stream_of(out);
  by_dtype(out.dtype(), [&](auto tag) {
    using T = decltype(tag);
    constexpr int V = Vec<T>::n;
    // Each row start must stay 16-byte aligned for vector access: inter and 2*inter in elements.
    bool vec = (inter % V == 0) && aligned16(gate_up.data_ptr()) && aligned16(out.data_ptr());
    int64_t work = vec ? inter / V : inter;
    int64_t per_row = (work + 255) / 256;
    int gx = static_cast<int>(per_row < 1 ? 1 : (per_row > 64 ? 64 : per_row));
    fused_kernel<T><<<dim3(gx, static_cast<unsigned>(rows)), 256, 0, s>>>(
        static_cast<const T*>(gate_up.data_ptr()), static_cast<T*>(out.data_ptr()), inter, vec);
  });
  launch_check();
}

void swiglu_pair(ffi::TensorView gate, ffi::TensorView up, ffi::TensorView out) {
  check(gate, "gate"); check(up, "up"); check(out, "out");
  same_device(gate, up); same_device(gate, out);
  if (gate.numel() != up.numel() || gate.numel() != out.numel()) TVM_FFI_THROW(ValueError) << "size mismatch";
  if (out.numel() == 0) return;
  cudaStream_t s = stream_of(out);
  by_dtype(out.dtype(), [&](auto tag) {
    using T = decltype(tag);
    constexpr int V = Vec<T>::n;
    bool vec = aligned16(gate.data_ptr()) && aligned16(up.data_ptr()) && aligned16(out.data_ptr());
    int64_t work = vec ? out.numel() / V : out.numel();
    pair_kernel<T><<<blocks(work), 256, 0, s>>>(static_cast<const T*>(gate.data_ptr()),
                                                static_cast<const T*>(up.data_ptr()),
                                                static_cast<T*>(out.data_ptr()), out.numel(), vec);
  });
  launch_check();
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(swiglu_fused, swiglu_fused);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(swiglu_pair, swiglu_pair);
