#include <tvm/ffi/function.h>
#include <tvm/ffi/error.h>
#include <csignal>
namespace ffi = tvm::ffi;
int64_t boom_exc(int64_t) { TVM_FFI_THROW(ValueError) << "plugin rejected input"; return 0; }
int64_t boom_segv(int64_t) { *(volatile int*)0 = 1; return 0; }
TVM_FFI_DLL_EXPORT_TYPED_FUNC(boom_exc, boom_exc);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(boom_segv, boom_segv);
