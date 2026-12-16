#pragma once
#include "bf16_projection_cache.cuh"
#include "cuda_device_profile.h"
#include "bf16_rows.cuh"
#ifdef MUXRT_SHORT_BF16
#include "bf16_panel_pipeline.cuh"
#include <numeric>
#endif
#include "kernel_pair_tuning.cuh"

namespace muxrt::cuda {
namespace bf16_panel_detail {
// A long projection can occupy the entire output arena. Save only the
// columns about to be overwritten, then restore the full GEMM bits even
// when a candidate fails. One block covers 256 channels of one token.
template<bool Compare>
static __global__ void reference_panel(__nv_bfloat16* output,unsigned stride,
                                       __nv_bfloat16* saved,unsigned* changed) {
    const unsigned col=blockIdx.x*blockDim.x+threadIdx.x;
    auto& value=output[blockIdx.y*stride+col];
    auto& reference=saved[blockIdx.y*gridDim.x*blockDim.x+col];
    if constexpr (Compare) {
        if (__bfloat16_as_ushort(value)!=__bfloat16_as_ushort(reference))
            atomicExch(changed,1u);
        value=reference;
    } else reference=value;
}
} // namespace bf16_panel_detail


// Consume a panel of restored weights while it can still reside in L2.
// Keep K intact. The input and full-width destination stay in place.
template<unsigned Shapes>
class Bf16PanelPlan {
    using B=__nv_bfloat16;
    static constexpr unsigned short_limit=512,limit=4096;
    enum Variant : unsigned { panel_blas, full_blas, panel_tile, panel_square, panel_wave, pipeline };
#ifdef MUXRT_SHORT_BF16
    bf16_panel_detail::Pipeline overlap[Shapes];
    static constexpr unsigned variants=6;
#else
    static constexpr unsigned variants=2;
#endif
    KernelTuning<short_limit/8,Shapes,variants> choices;
    KernelTuning<(limit-short_limit)/32,Shapes,2> long_choices;
    KernelTimingFile<decltype(choices)> timings;
    KernelTimingFile<decltype(long_choices)> long_timings;
    const Bf16Gemm* owner=nullptr;
    // Zero denotes an unseen shape. A rejected tile cannot disable its peers.
    static constexpr unsigned reference=1u<<full_blas;
    struct Shape {
        unsigned m=0,k=0,lanes=0;
        unsigned char matches[limit+1]={};
    } shapes[Shapes];
    size_t l2=0,capacity=0;
    unsigned sms=0;

    static void check(cudaError_t rc) {
        if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    // Preserve the persistent-buffer path for providers with a fixed arena.
    struct FixedScratch {
        B* ptr;
        size_t bytes;
        size_t grant_bytes() const { return bytes; }
        template<class Use>
        bool with_workspace(size_t requested,cudaStream_t,Use&& use) {
            if (requested>bytes) return false;
            use(ptr);
            return true;
        }
    };
public:
    void begin() { choices.begin(); long_choices.begin(); }
    // A partly resident plan may restore only one layer per turn.
    void finish() { choices.finish_incremental(); long_choices.finish_incremental(); }

    void prepare(const muxrt_cuda_device_v1& hardware,size_t output_elements) {
        l2=hardware.l2_bytes;
        sms=hardware.sms>0 ? unsigned(hardware.sms) : 0;
        capacity=output_elements;
    }

    void prepare(int device,size_t output_elements) {
        int bytes=0;
        check(cudaDeviceGetAttribute(&bytes,cudaDevAttrL2CacheSize,device));
        if (bytes>0) l2=bytes;
        int units=0;
        check(cudaDeviceGetAttribute(&units,cudaDevAttrMultiProcessorCount,device));
        sms=units>0 ? unsigned(units) : 0;
        capacity=output_elements;
    }

    struct Hits { bool short_rows=false,long_rows=false; };
    Hits attach_cache(const std::filesystem::path& root,const std::string& provenance,
                      const Bf16Gemm& gemm,const std::array<ProjectionSite,Shapes>& sites) {
        if (!l2 || root.empty()) return {};
        const auto key=bind_projection_sites(shapes,sites,gemm,provenance);
        if (key.empty()) return {};
        owner=&gemm;
        const auto base="bf16-panel-v3/"+std::to_string(l2)+"/";
        timings.attach(choices,root,base+"short-overlap/"+std::to_string(sms)+"/"+key);
        long_timings.attach(long_choices,root,base+"long/"+key);
        return {timings.restored(),long_timings.restored()};
    }

    // Reserve at least half the cache for packed weights and activations.
    static unsigned panel_rows(unsigned m,unsigned k,size_t cache) {
        // Even a matrix smaller than L2 competes with the compressed
        // source, output and input. Try panels above half the cache.
        if (!cache || !k || size_t(m)*k*sizeof(B)<=cache/2) return 0;
        while (size_t(m)*k*sizeof(B)>cache/2 && m%512==0) m/=2;
        return m>=256 && size_t(m)*k*sizeof(B)<=cache/2 ? m : 0;
    }

    // Try a smaller restored strip with an integral number of blocks
    // per SM. Leave more L2 for activations and bound the launch count.
    // Only the last strip may have fewer rows. K is never partitioned.
    static unsigned wave_rows(unsigned m,unsigned n,unsigned panel,unsigned units) {
#ifdef MUXRT_SHORT_BF16
        if (!units || !panel || m/panel<4 || n<128 || n>short_limit) return 0;
        const bool tail=(n-1)%64<32;
        const unsigned tokens=tail ? TailPanel::tokens : SquarePanel::tokens;
        const unsigned channels=tail ? TailPanel::channels : SquarePanel::channels;
        const unsigned blocks=(n+tokens-1)/tokens;
        const size_t step=size_t(units/std::gcd(units,blocks))*channels;
        const size_t rows=(size_t(panel)*3/4)/step*step;
        if (rows>=panel/2) return unsigned(rows);
#endif
        return 0;
    }

    template<unsigned Lanes>
    bool try_product(const Bf16Gemm& gemm,const unsigned* packed,B* scratch,
                     const B* x,B* out,unsigned m,unsigned k,unsigned n) {
        return try_product<Lanes>(gemm,packed,scratch,x,out,m,k,n,size_t(m)*k*sizeof(B));
    }

    // A fixed pool can lend less scratch after validation. Never let a
    // previous winner override the caller's current byte allowance.
    template<unsigned Lanes>
    bool try_product(const Bf16Gemm& gemm,const unsigned* packed,B* scratch,
                     const B* x,B* out,unsigned m,unsigned k,unsigned n,size_t scratch_bytes) {
        if (!scratch) return false;
        FixedScratch fixed{scratch,scratch_bytes};
        return try_product_pooled<Lanes>(gemm,packed,fixed,x,out,m,k,n,scratch_bytes);
    }

    // The reference comparison needs the full matrix once per exact shape.
    // A refused loan must leave the shape slot and destination untouched.
    template<unsigned Lanes,class Pool>
    bool try_product_pooled(const Bf16Gemm& gemm,const unsigned* packed,Pool& pool,
                            const B* x,B* out,unsigned m,unsigned k,unsigned n,size_t scratch_bytes) {
        if (owner && owner!=&gemm) return false;
        if (n<2 || n>limit || !m || m%256 || !k || k%(8*Lanes)) return false;
        if (size_t(m)*k>UINT32_MAX) return false;
        const bool wide=n>short_limit;
        const unsigned base=panel_rows(m,k,l2);
        // Longer inputs need more L2 for activation tiles. Split the
        // half-cache panel only when enough output rows remain per GEMM.
        const unsigned panel=wide ? base/2 : base;
        const size_t count=size_t(m)*n;
        const size_t panel_bytes=size_t(panel)*k*sizeof(B);
        const size_t full_bytes=size_t(m)*k*sizeof(B);
        const unsigned wave=wave_rows(m,n,panel,sms);
        const size_t wave_bytes=size_t(wave)*k*sizeof(B);
        const size_t pipeline_bytes=wave_bytes+sizeof(const unsigned*);
        if (!base || count>capacity || scratch_bytes<(wave ? wave_bytes : panel_bytes)) return false;
        if (wide) {
            if (panel%256 || m/base<4 || size_t(panel)*(k+n)+2>size_t(m)*k) return false;
        } else if (2*count+2>capacity) return false;
        unsigned i=0;
        while (i<Shapes && shapes[i].m && (shapes[i].m!=m || shapes[i].k!=k || shapes[i].lanes!=Lanes)) ++i;
        if (i==Shapes) return false;
        auto& shape=shapes[i];
        auto& match=shape.matches[n];
        if (match==reference) return false;
        const unsigned tiles=m*k/256;
        auto run=[&](B* scratch,B* dst,unsigned variant,unsigned* probe=nullptr) {
#ifdef MUXRT_SHORT_BF16
            if (variant==pipeline)
                return overlap[i].template run<Lanes>(packed,scratch,x,dst,m,k,n,wave/2);
#endif
            const unsigned width=variant==panel_wave ? wave : panel;
            auto saved=scratch+size_t(width)*k;
            const dim3 grid(panel/256,n);
            auto restore=bf16_rows::materialize<Lanes>;
#ifdef MUXRT_SHORT_BF16
            if (variant==panel_tile || variant==panel_square || variant==panel_wave)
                restore=bf16_rows::materialize<Lanes,true>;
#endif
            for (unsigned row=0;row<m;row+=width) {
                const unsigned rows=std::min(width,m-row);
                if (probe) bf16_panel_detail::reference_panel<false><<<grid,256>>>(dst+row,m,saved,probe);
                restore<<<rows*k/1024,128>>>(packed,scratch,tiles,k,row*k/256);
#ifdef MUXRT_SHORT_BF16
                if (variant==panel_square || (variant==panel_wave && (n-1)%64>=32)) {
                    SquarePanel::product(scratch,x,dst+row,rows,n,k,m);
                    continue;
                }
                if (variant==panel_tile || variant==panel_wave) {
                    TailPanel::product(scratch,x,dst+row,rows,n,k,m);
                    continue;
                }
#endif
                gemm.product(scratch,x,dst+row,panel,k,n,m);
                if (probe) bf16_panel_detail::reference_panel<true><<<grid,256>>>(dst+row,m,saved,probe);
            }
        };
        auto full=[&](B* scratch) {
            bf16_rows::materialize<Lanes><<<tiles/4,128>>>(packed,scratch,tiles,k);
            gemm.product(scratch,x,out,m,k,n);
        };
        if (match) {
            // Include restoration in all timings. Never split K or
            // compare isolated GEMMs with different cache histories.
            auto launch=[&](unsigned variant,void* ptr) {
                auto scratch=static_cast<B*>(ptr);
                if (variant==full_blas) full(scratch);
                else run(scratch,out,variant);
            };
            if (wide) {
                const std::array<KernelOption,2> options{{{panel_bytes},{full_bytes}}};
                return long_choices.try_run_pooled(i,(n-short_limit-1)/32,options,scratch_bytes,
                                                   pool,cudaStreamPerThread,launch);
            }
            std::array<KernelOption,variants> options{};
            for (unsigned v=0;v<variants;++v)
                options[v]={v==pipeline ? pipeline_bytes : v==panel_wave ? wave_bytes : panel_bytes,
                            bool(match & (1u<<v))};
            options[full_blas].workspace_bytes=full_bytes;
            return choices.try_run_pooled(i,(n-1)/8,options,scratch_bytes,
                                          pool,cudaStreamPerThread,launch);
        }
        if (scratch_bytes<full_bytes) return false;
        return pool.with_workspace(full_bytes,cudaStreamPerThread,[&](void* ptr) {
            auto scratch=static_cast<B*>(ptr);
            shape.m=m;
            shape.k=k;
            shape.lanes=Lanes;
            // A new output width can change cuBLAS reduction order. Compare
            // one layer before reusing the decision for this exact shape.
            full(scratch);
            auto changed=reinterpret_cast<unsigned*>(wide ? scratch+size_t(panel)*(k+n) : out+2*count);
            check(cudaMemsetAsync(changed,0,sizeof(unsigned)));
            // The wide path has only one alternate, in bit zero.
            unsigned eligible=(1u<<(wide ? 2 : variants))-1u;
            if (!wave) eligible&=~(1u<<panel_wave);
            // Each half must cover whole channel blocks, including a
            // potentially shorter final panel. The address follows both halves.
            if (!wave || wave%256 || pipeline_bytes>panel_bytes) eligible&=~(1u<<pipeline);
            if (wide) {
                run(scratch,out,panel_blas,changed);
            } else {
                for (unsigned v=0;v<variants;++v) {
                    if (v==full_blas || !(eligible & (1u<<v))) continue; // Full cuBLAS is the reference.
                    run(scratch,out+count,v);
                    compare_projection<<<count/256,256>>>(out,out+count,changed,1u<<v);
                }
            }
            unsigned mismatch;
            check(cudaMemcpy(&mismatch,changed,sizeof(unsigned),cudaMemcpyDeviceToHost));
            match=eligible & ~mismatch;
        });
    }
};
} // namespace muxrt::cuda
