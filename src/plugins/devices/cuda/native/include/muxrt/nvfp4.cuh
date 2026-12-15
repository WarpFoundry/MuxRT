#pragma once
#include <cublasLt.h>
#include <dlfcn.h>
#include <map>
#include <cstring>
#include <type_traits>
#include <tuple>
#include <stdexcept>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace muxrt::cuda::nvfp4 {
// 128 rows by four scale bytes per tile. Each row covers 64 channels.
__host__ __device__ inline unsigned scale_slot(unsigned row,unsigned group,unsigned groups) {
    return ((row/128)*(groups/4)+group/4)*512+(row%32)*16+((row/32)%4)*4+group%4;
}

// The two approximate reciprocals fix the rounding at E2M1 midpoints.
__device__ inline float reciprocal(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));
    return y;
}

// The producer passes already rounded BF16 values in lane order.
template<unsigned Width>
__device__ inline void store(unsigned char* codes,unsigned char* scales,float global,
                             unsigned i,unsigned groups,const float (&values)[Width]) {
    constexpr unsigned lanes=16/Width;
    const unsigned idx=i/lanes,row=idx/groups;
    float peak=0.f;
    #pragma unroll
    for(unsigned j=0;j<Width;++j) peak=fmaxf(peak,fabsf(values[j]));
    #pragma unroll
    for(unsigned step=1;step<lanes;step*=2)
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,step));
    __nv_fp8_e4m3 scale((peak/6.f)*global);
    if(i%lanes==0) scales[scale_slot(row,idx-row*groups,groups)]=scale.__x;
    float factor=!scale.__x ? 0.f : reciprocal(float(scale)*reciprocal(global));
    unsigned result=0;
    #pragma unroll
    for(unsigned j=0;j<Width/2;++j) {
        auto pair=make_float2(values[2*j]*factor,values[2*j+1]*factor);
        result|=unsigned(__nv_cvt_float2_to_fp4x2(pair,__NV_E2M1,cudaRoundNearest))<<(8*j);
    }
    using Word=std::conditional_t<Width==8,unsigned,unsigned short>;
    reinterpret_cast<Word*>(codes)[i]=Word(result);
}

// A scale covers 16 channels. Decode uses four lanes per group. On
// longer BF16 turns each lane reads a full aligned 16-byte vector.
template<bool Gated,unsigned Width=4,class T>
__global__ void pack(const T* in,unsigned char* codes,unsigned char* scales,
                     unsigned rows,unsigned groups,float global) {
    static_assert(Width==4 || (Width==8 && std::is_same_v<T,__nv_bfloat16>));
    constexpr unsigned lanes=16/Width;
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned idx=i/lanes;
    if(idx>=rows*groups) return;
    const unsigned row=idx/groups;
    const T* src=in+i*Width+(Gated ? row*groups*16 : 0);
    T gate[Width],up[Width];
    if constexpr(Width==8) {
        uint4 word=*reinterpret_cast<const uint4*>(src);
        memcpy(gate,&word,16);
        if constexpr(Gated) {
            word=*reinterpret_cast<const uint4*>(src+groups*16);
            memcpy(up,&word,16);
        }
    }
    float values[Width];
    #pragma unroll
    for(unsigned j=0;j<Width;++j) {
        float a=float(Width==8 ? gate[j] : src[j]);
        if constexpr(Gated) {
            float b=float(Width==8 ? up[j] : src[groups*16+j]);
            a=__fdividef(a,1.f+expf(-a))*b;
        }
        values[j]=float(__nv_bfloat16(a));
    }
    store<Width>(codes,scales,global,i,groups,values);
}

struct Weight {
    unsigned char *codes=nullptr, *scales=nullptr;
    float global=0, alpha=0;
};

// One handle and fixed workspace per worker. Scale addresses change with
// the layer, while the algorithm and matrix layouts depend only on shape.
class Gemm {
    struct Library {
        void* module=dlopen("libcublasLt.so.13",RTLD_NOW|RTLD_LOCAL);
        template<class T> T find(const char* name) const {
            return module ? reinterpret_cast<T>(dlsym(module,name)) : nullptr;
        }
        decltype(&cublasLtCreate) Create=find<decltype(Create)>("cublasLtCreate");
        decltype(&cublasLtDestroy) Destroy=find<decltype(Destroy)>("cublasLtDestroy");
        decltype(&cublasLtMatmulDescCreate) MatmulDescCreate=find<decltype(MatmulDescCreate)>("cublasLtMatmulDescCreate");
        decltype(&cublasLtMatmulDescDestroy) MatmulDescDestroy=find<decltype(MatmulDescDestroy)>("cublasLtMatmulDescDestroy");
        decltype(&cublasLtMatmulDescSetAttribute) MatmulDescSetAttribute=find<decltype(MatmulDescSetAttribute)>("cublasLtMatmulDescSetAttribute");
        decltype(&cublasLtMatrixLayoutCreate) MatrixLayoutCreate=find<decltype(MatrixLayoutCreate)>("cublasLtMatrixLayoutCreate");
        decltype(&cublasLtMatrixLayoutDestroy) MatrixLayoutDestroy=find<decltype(MatrixLayoutDestroy)>("cublasLtMatrixLayoutDestroy");
        decltype(&cublasLtMatmulPreferenceCreate) MatmulPreferenceCreate=find<decltype(MatmulPreferenceCreate)>("cublasLtMatmulPreferenceCreate");
        decltype(&cublasLtMatmulPreferenceDestroy) MatmulPreferenceDestroy=find<decltype(MatmulPreferenceDestroy)>("cublasLtMatmulPreferenceDestroy");
        decltype(&cublasLtMatmulPreferenceSetAttribute) MatmulPreferenceSetAttribute=find<decltype(MatmulPreferenceSetAttribute)>("cublasLtMatmulPreferenceSetAttribute");
        decltype(&cublasLtMatmulAlgoGetHeuristic) MatmulAlgoGetHeuristic=find<decltype(MatmulAlgoGetHeuristic)>("cublasLtMatmulAlgoGetHeuristic");
        decltype(&cublasLtMatmul) Matmul=find<decltype(Matmul)>("cublasLtMatmul");
        ~Library() { if(module) dlclose(module); }
    };
    static const Library& api() {
        static const Library lib;
        return lib;
    }
    static void check(cublasStatus_t status) {
        if(status!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("NVFP4 cuBLASLt status "+std::to_string(int(status)));
    }
    struct Plan {
        cublasLtMatmulDesc_t desc=nullptr;
        cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
        cublasLtMatmulHeuristicResult_t result{};
        ~Plan() {
            for(auto layout:{a,b,c}) if(layout) api().MatrixLayoutDestroy(layout);
            if(desc) api().MatmulDescDestroy(desc);
        }
        template<class T>
        void set(cublasLtMatmulDescAttributes_t key,T value) {
            check(api().MatmulDescSetAttribute(desc,key,&value,sizeof(value)));
        }
    };
    std::map<std::tuple<unsigned,unsigned,unsigned>,Plan> plans;
    cublasLtHandle_t handle=nullptr;
    cublasLtMatmulPreference_t pref=nullptr;
    void* workspace=nullptr;
public:
    static constexpr size_t workspace_bytes=4u<<20;
    Gemm()=default;
    Gemm(const Gemm&)=delete;
    Gemm& operator=(const Gemm&)=delete;
    ~Gemm() {
        plans.clear();
        if(pref) api().MatmulPreferenceDestroy(pref);
        if(handle) api().Destroy(handle);
    }
    static bool available() {
        auto& l=api();
        return l.Create &&
               l.Destroy &&
               l.MatmulDescCreate &&
               l.MatmulDescDestroy &&
               l.MatmulDescSetAttribute &&
               l.MatrixLayoutCreate &&
               l.MatrixLayoutDestroy &&
               l.MatmulPreferenceCreate &&
               l.MatmulPreferenceDestroy &&
               l.MatmulPreferenceSetAttribute &&
               l.MatmulAlgoGetHeuristic &&
               l.Matmul;
    }
    void prepare(void* memory) {
        if(!available() || !memory || handle) throw std::runtime_error("invalid NVFP4 setup");
        workspace=memory;
        check(api().Create(&handle));
        check(api().MatmulPreferenceCreate(&pref));
        size_t bytes=workspace_bytes;
        // Split-K changes BF16 rounding before the next activation quantizer.
        uint32_t reductions=CUBLASLT_REDUCTION_SCHEME_NONE;
        check(api().MatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                &reductions,sizeof(reductions)));
        check(api().MatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &bytes,sizeof(bytes)));
    }
    template<bool Gated=false,class T>
    void product(const Weight& w,const T* in,__nv_bfloat16* out,unsigned n,unsigned k,unsigned m,
                 unsigned char* scratch) {
        auto xs=scratch+size_t(m)*k/2;
        if constexpr(std::is_same_v<T,__nv_bfloat16>) {
            if(m>=16 && k%512==0 && reinterpret_cast<uintptr_t>(in)%16==0)
                pack<Gated,8><<<m*(k/512),64>>>(in,scratch,xs,m,k/16,w.global);
            else pack<Gated><<<(m*k/4+127)/128,128>>>(in,scratch,xs,m,k/16,w.global);
        } else pack<Gated><<<(m*k/4+127)/128,128>>>(in,scratch,xs,m,k/16,w.global);
        packed_product(w,out,n,k,m,scratch);
    }
    void packed_product(const Weight& w,__nv_bfloat16* out,unsigned n,unsigned k,unsigned m,
                        unsigned char* scratch) {
        auto xs=scratch+size_t(m)*k/2;
        auto [it,created]=plans.try_emplace(std::make_tuple(m,n,k));
        Plan& p=it->second;
        if(created) {
            check(api().MatmulDescCreate(&p.desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
            p.set(CUBLASLT_MATMUL_DESC_TRANSA,CUBLAS_OP_T);
            p.set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
            p.set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
            check(api().MatrixLayoutCreate(&p.a,CUDA_R_4F_E2M1,k,n,k));
            check(api().MatrixLayoutCreate(&p.b,CUDA_R_4F_E2M1,k,m,k));
            check(api().MatrixLayoutCreate(&p.c,CUDA_R_16BF,n,m,n));
        }
        p.set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,w.scales);
        p.set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,xs);
        if(created) {
            int count=0;
            check(api().MatmulAlgoGetHeuristic(handle,p.desc,p.a,p.b,p.c,p.c,pref,1,&p.result,&count));
            if(!count) throw std::runtime_error("no native NVFP4 GEMM algorithm");
        }
        float zero=0;
        check(api().Matmul(handle,p.desc,&w.alpha,w.codes,p.a,scratch,p.b,&zero,out,p.c,out,p.c,
                           &p.result.algo,workspace,workspace_bytes,cudaStreamPerThread));
    }
};
} // namespace muxrt::cuda::nvfp4
