#pragma once
#include "lt_api.hpp"
#include <cuda_bf16.h>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <tuple>

namespace muxrt::cuda {
// Worker-local plans. Matrix addresses are deliberately not cached. Layouts
// describe contiguous row-major BF16 projections with FP32 accumulation.
class Bf16Lt : private LtApi {
    struct Plan {
        cublasLtMatrixLayout_t w=nullptr,x=nullptr,y=nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool ready=false;
        ~Plan() {
            for(auto layout:{w,x,y}) if(layout) api().MatrixLayoutDestroy(layout);
        }
    };
    std::map<std::tuple<int,int,int>,Plan> plans;
    cublasLtHandle_t handle=nullptr;
    cublasLtMatmulPreference_t pref=nullptr;
    cublasLtMatmulDesc_t op=nullptr;
    bool enabled=false;

    bool prepare(Plan& p,int m,int n,int k) {
        if(api().MatrixLayoutCreate(&p.w,CUDA_R_16BF,k,m,k) ||
           api().MatrixLayoutCreate(&p.x,CUDA_R_16BF,k,n,k) ||
           api().MatrixLayoutCreate(&p.y,CUDA_R_16BF,m,n,m)) return false;
        cublasLtMatmulHeuristicResult_t choice{};
        int count=0;
        if(api().MatmulAlgoGetHeuristic(handle,op,p.w,p.x,p.y,p.y,pref,1,&choice,&count) ||
           count!=1 || choice.state!=CUBLAS_STATUS_SUCCESS || choice.workspaceSize!=0) return false;
        p.algo=choice.algo;
        return true;
    }
public:
    Bf16Lt() {
        // A nonzero search budget exposes additional algorithms even when
        // the winning plan uses no scratch. Never grant or allocate this
        // budget. A split reduction can change answers and is excluded.
        size_t search=4u<<20;
        uint32_t reductions=CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasOperation_t trans=CUBLAS_OP_T;
        enabled=available() && !api().Create(&handle) &&
            !api().MatmulPreferenceCreate(&pref) &&
            !api().MatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,&reductions,sizeof(reductions)) &&
            !api().MatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&search,sizeof(search)) &&
            !api().MatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F) &&
            !api().MatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans));
    }
    Bf16Lt(const Bf16Lt&)=delete;
    Bf16Lt& operator=(const Bf16Lt&)=delete;
    ~Bf16Lt() {
        plans.clear();
        if(op) api().MatmulDescDestroy(op);
        if(pref) api().MatmulPreferenceDestroy(pref);
        if(handle) api().Destroy(handle);
    }
    bool product(const __nv_bfloat16* w,const __nv_bfloat16* x,__nv_bfloat16* y,int m,int n,int k) {
        // Default Lt preferences assume 256-byte base alignment. Tail
        // views may start inside a larger arena and use the fallback.
        if(!enabled || ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x) |
                         reinterpret_cast<uintptr_t>(y)) & 255u)) return false;
        auto [it,inserted]=plans.try_emplace(std::make_tuple(m,n,k));
        auto& p=it->second;
        if(inserted) p.ready=prepare(p,m,n,k);
        if(!p.ready) return false;
        const float one=1,zero=0;
        auto rc=api().Matmul(handle,op,&one,w,p.w,x,p.x,&zero,y,p.y,y,p.y,
                            &p.algo,nullptr,0,cudaStreamPerThread);
        if(rc!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("BF16 cuBLASLt projection failed: "+std::to_string(int(rc)));
        return true;
    }
};
} // namespace muxrt::cuda
