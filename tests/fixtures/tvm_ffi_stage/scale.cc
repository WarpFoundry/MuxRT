#include <tvm/ffi/function.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/module.h>
namespace ffi = tvm::ffi;
// y[i] = x[i] * k   (插件算子: 输入/输出是 DLTensor, 零拷贝)
void scale(ffi::TensorView x, ffi::TensorView y, double k) {
  const float* xp = static_cast<const float*>(x.data_ptr());
  float* yp = static_cast<float*>(y.data_ptr());
  for (int64_t i = 0; i < x.shape()[0]; ++i) yp[i] = static_cast<float>(xp[i] * k);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scale, scale);
