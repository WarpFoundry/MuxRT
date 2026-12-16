#pragma once
#include "bf16_gemm.cuh"
#include "bf16_rows.cuh"
#ifdef MUXRT_SHORT_BF16
#include "bf16_short.cuh"
#endif
#include "kernel_pair_tuning.cuh"

namespace muxrt::cuda {
// Consume a panel of restored weights while it can still reside in L2.
// Keep K intact. The input and full-width destination stay in place.
template<unsigned Shapes>
class Bf16PanelPlan {
    using B=__nv_bfloat16;
    static constexpr unsigned limit=512;
    enum Variant : unsigned { panel_blas, full_blas, panel_tile };
#ifdef MUXRT_SHORT_BF16
    static constexpr unsigned variants=3;
#else
    static constexpr unsigned variants=2;
#endif
    KernelTuning<limit/8,Shapes,variants> choices;
    enum class Match : unsigned char { unknown, different, equal };
    struct Shape {
        unsigned m=0,k=0;
        Match matches[limit+1]={};
    } shapes[Shapes];
    size_t l2=0,capacity=0;

    static void check(cudaError_t rc) {
        if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
public:
    void begin() { choices.begin(); }
    void finish() { choices.finish(); }

    void prepare(int device,size_t output_elements) {
        int bytes=0;
        check(cudaDeviceGetAttribute(&bytes,cudaDevAttrL2CacheSize,device));
        if (bytes>0) l2=bytes;
        capacity=output_elements;
    }

    // Reserve at least half the cache for packed weights and activations.
    static unsigned panel_rows(unsigned m,unsigned k,size_t cache) {
        if (!cache || !k || size_t(m)*k*sizeof(B)<cache) return 0;
        while (size_t(m)*k*sizeof(B)>cache/2 && m%512==0) m/=2;
        return m>=256 && size_t(m)*k*sizeof(B)<=cache/2 ? m : 0;
    }

    template<unsigned Lanes>
    bool try_product(const Bf16Gemm& gemm,const unsigned* packed,B* scratch,
                     const B* x,B* out,unsigned m,unsigned k,unsigned n) {
        if (n<2 || n>limit || !m || m%256 || k%(8*Lanes)) return false;
        const unsigned panel=panel_rows(m,k,l2);
        const size_t count=size_t(m)*n;
        if (!panel || 2*count+2>capacity) return false;
        unsigned i=0;
        while (i<Shapes && shapes[i].m && (shapes[i].m!=m || shapes[i].k!=k)) ++i;
        if (i==Shapes) return false;
        auto& shape=shapes[i];
        shape.m=m;
        shape.k=k;
        auto& match=shape.matches[n];
        if (match==Match::different) return false;
        const unsigned tiles=m*k/256;
        auto run=[&](B* dst,unsigned variant) {
            for (unsigned row=0;row<m;row+=panel) {
                bf16_rows::materialize<Lanes><<<panel*k/1024,128>>>(packed,scratch,tiles,k,row*k/256);
#ifdef MUXRT_SHORT_BF16
                if (variant==panel_tile) {
                    short_bf16_tile<128,4,32,64>(scratch,x,dst+row,panel,n,k,m);
                    continue;
                }
#endif
                gemm.product(scratch,x,dst+row,panel,k,n,m);
            }
        };
        auto full=[&]() {
            bf16_rows::materialize<Lanes><<<tiles/4,128>>>(packed,scratch,tiles,k);
            gemm.product(scratch,x,out,m,k,n);
        };
        if (match==Match::equal) {
            // Include restoration in all timings. Never split K or
            // compare isolated GEMMs with different cache histories.
            choices.run(i,(n-1)/8,[&](unsigned variant) {
                if (variant!=full_blas) run(out,variant);
                else full();
            },cudaStreamPerThread);
            return true;
        }
        // A new output width can change cuBLAS reduction order. Compare
        // one layer before reusing the decision for this exact shape.
        full();
        auto changed=reinterpret_cast<unsigned*>(out+2*count);
        check(cudaMemsetAsync(changed,0,sizeof(unsigned)));
        // Reuse the comparison buffer and accumulate any mismatch.
        for (unsigned v=0;v<variants;++v) {
            if (v==full_blas) continue; // Full cuBLAS is the reference.
            run(out+count,v);
            compare_projection<<<count/256,256>>>(out,out+count,changed);
        }
        unsigned mismatch;
        check(cudaMemcpy(&mismatch,changed,sizeof(unsigned),cudaMemcpyDeviceToHost));
        match=mismatch ? Match::different : Match::equal;
        return true;
    }
};
} // namespace muxrt::cuda
