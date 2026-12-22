#pragma once
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include "cublas_loader.hpp"
#include <stdexcept>
#include <type_traits>

namespace muxrt::cuda {
// Resolve one optional vendor ABI from the system loader. Inspection
// checks symbols only and never creates a CUDA context or a handle.
class Bf16Gemm {
    struct Library {
        void* module=open_blas("libcublas.so.13");
        template<class T> T find(const char* name) const {
            return module ? reinterpret_cast<T>(dlsym(module,name)) : nullptr;
        }
        decltype(&cublasCreate_v2) create=find<decltype(create)>("cublasCreate_v2");
        decltype(&cublasDestroy_v2) destroy=find<decltype(destroy)>("cublasDestroy_v2");
        decltype(&cublasSetStream_v2) stream=find<decltype(stream)>("cublasSetStream_v2");
        decltype(&cublasSetWorkspace_v2) workspace=find<decltype(workspace)>("cublasSetWorkspace_v2");
        using Gemm=cublasStatus_t (*)(cublasHandle_t,cublasOperation_t,cublasOperation_t,
            int,int,int,const void*,const void*,cudaDataType_t,int,const void*,cudaDataType_t,int,
            const void*,void*,cudaDataType_t,int,cublasComputeType_t,cublasGemmAlgo_t);
        static_assert(std::is_same_v<Gemm,decltype(static_cast<Gemm>(&cublasGemmEx))>);
        Gemm gemm=find<Gemm>("cublasGemmEx");
        using Batch=cublasStatus_t (*)(cublasHandle_t,cublasOperation_t,cublasOperation_t,
            int,int,int,const void*,const void*,cudaDataType_t,int,long long,
            const void*,cudaDataType_t,int,long long,const void*,void*,cudaDataType_t,
            int,long long,int,cublasComputeType_t,cublasGemmAlgo_t);
        static_assert(std::is_same_v<Batch,decltype(static_cast<Batch>(&cublasGemmStridedBatchedEx))>);
        Batch batch=find<Batch>("cublasGemmStridedBatchedEx");
        decltype(&cublasGetVersion_v2) version=find<decltype(version)>("cublasGetVersion_v2");
        decltype(&cublasSetMathMode) mode=find<decltype(mode)>("cublasSetMathMode");
        ~Library() { if (module) dlclose(module); }
    };
    static const Library& api() {
        static const Library lib;
        return lib;
    }
    cublasHandle_t handle=nullptr;
    bool full=false, scratch=false;
    static void check(cublasStatus_t status) {
        if (status!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLAS BF16 operation failed, status "+std::to_string(int(status)));
    }
public:
    static constexpr size_t workspace_bytes=4u<<20;
    bool supports_batch() const { return handle && full && api().batch; }
    struct Layout { int leading; long long stride; };
    // Each batch computes a row-major [rows,columns] product. A shared
    // read-only matrix has zero batch stride. Outputs must be disjoint.
    void batch(const __nv_bfloat16* input,Layout x,const __nv_bfloat16* matrix,Layout w,
               __nv_bfloat16* output,Layout y,int rows,int columns,int inner,
               int count,bool transpose_matrix) const {
        const float one=1,zero=0;
        check(api().batch(handle,transpose_matrix ? CUBLAS_OP_T : CUBLAS_OP_N,CUBLAS_OP_N,
                          columns,rows,inner,&one,matrix,CUDA_R_16BF,w.leading,w.stride,
                          input,CUDA_R_16BF,x.leading,x.stride,&zero,output,CUDA_R_16BF,
                          y.leading,y.stride,count,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    Bf16Gemm()=default;
    Bf16Gemm(const Bf16Gemm&)=delete;
    Bf16Gemm& operator=(const Bf16Gemm&)=delete;
    ~Bf16Gemm() { if (handle) api().destroy(handle); }
    static bool available() {
        const auto& l=api();
        return l.create && l.destroy && l.stream && l.workspace && l.gemm;
    }
    static bool supports_full_reduction() { return available() && api().mode; }
    void prepare(void* workspace,bool full_reduction=false) {
        if (full_reduction && !supports_full_reduction())
            throw std::runtime_error("full BF16 reduction requires cublasSetMathMode");
        if (!available() || (!workspace && !full_reduction) || handle) throw std::runtime_error("invalid BF16 GEMM setup");
        check(api().create(&handle));
        if (full_reduction)
            check(api().mode(handle,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        check(api().stream(handle,cudaStreamPerThread));
        // A null workspace explicitly excludes algorithms requiring
        // scratch for partial results. Full reductions alone still allow
        // different FP32 summation trees as the batch changes.
        check(api().workspace(handle,workspace,workspace ? workspace_bytes : 0));
        full=full_reduction;
        scratch=workspace!=nullptr;
    }
    // Version lookup is optional. Missing metadata disables timing reuse
    // across processes without removing the cuBLAS implementation.
    std::string timing_identity() const {
        int version=0;
        if (!handle || !api().version || api().version(handle,&version)!=CUBLAS_STATUS_SUCCESS ||
            version<=0) return {};
        return std::to_string(version)+(full ? "/full/" : "/default/")+
               std::to_string(scratch ? workspace_bytes : 0);
    }
    // Activations [n,k], weights [m,k], output [n,m], all row-major.
    // A row panel writes its columns directly into the wider output.
    void product(const __nv_bfloat16* w,const __nv_bfloat16* a,__nv_bfloat16* out,
                 unsigned m,unsigned k,unsigned n,unsigned stride=0) const {
        const float one=1,zero=0;
        check(api().gemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,w,CUDA_R_16BF,k,
                         a,CUDA_R_16BF,k,&zero,out,CUDA_R_16BF,stride ? stride : m,CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
};
// Compare the projected prefix against the same rows of a full GEMM.
static __global__ void compare_projection(const __nv_bfloat16* full,const __nv_bfloat16* reduced,
                                          unsigned* changed,unsigned mask=1u) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (__bfloat16_as_ushort(full[i])!=__bfloat16_as_ushort(reduced[i]))
        atomicOr(changed,mask);
}

} // namespace muxrt::cuda
