#pragma once
#include "bf16_projection_cache.cuh"
#include "bf16_short.cuh"
#include "kernel_pair_tuning.cuh"
#include <bitset>

namespace muxrt::cuda {
// Only timing transfers across nearby row counts. Eight-row groups
// never cross a 32- or 64-row tile edge, including the switch at 128.
// Exact numerical eligibility remains private to each (M,K,N).
constexpr unsigned short_timing_bucket(unsigned n) { return (n-1)/8; }

// One plan per worker, fixed cuBLAS math/workspace policy and device.
// Caller owns the output arena and completes the per-thread stream before
// finish(). Unseen shapes keep the reference output for the whole turn.
template<unsigned Shapes>
class ShortBf16Plan {
    using B=__nv_bfloat16;
    // A zero mask is untested. Bit zero is the cuBLAS reference.
    static constexpr unsigned primary=0, standard=1, alternate=2;
    static constexpr unsigned short_limit=512, limit=1024;
    using Tuning=KernelTuning<short_timing_bucket(limit)+1,Shapes,3>;

    // The two tiles differ most just beyond a 64-row boundary.
    // Above 256 rows the original candidate spans 32 tokens, so also
    // consider a 64-token tile even on full blocks. Keep bucket edges aligned.
    static unsigned candidates(unsigned m,unsigned k,unsigned n) {
        if (n>short_limit) return (1u<<primary)|(1u<<standard);
        const bool extra=n>256 || (n>64 && (n-1)%64<32 && k<=2ull*m);
        return (1u<<primary)|(1u<<standard)|(extra ? 1u<<alternate : 0u);
    }
    struct Shape {
        unsigned m=0,k=0,lanes=0,pending=0;
        unsigned char matches[limit+1]={};
        // A one-off long prompt should not pay for another full projection.
        // Record demand only after a completed turn, never per layer.
        unsigned deferred=0;
        std::bitset<limit-short_limit> seen;
    } shapes[Shapes];
    Tuning choices;
    KernelTimingFile<decltype(choices)> timings;
    const Bf16Gemm* owner=nullptr;
    unsigned* flags=nullptr;
    size_t capacity=0;

    static void check(cudaError_t status) {
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
public:
    ShortBf16Plan()=default;
    ShortBf16Plan(const ShortBf16Plan&)=delete;
    ShortBf16Plan& operator=(const ShortBf16Plan&)=delete;
    ~ShortBf16Plan() { if (flags) cudaFreeHost(flags); }

    void prepare(size_t output_elements) {
        if (flags) throw std::logic_error("BF16 plan already prepared");
        check(cudaMallocHost(&flags,Shapes*sizeof(unsigned)));
        capacity=output_elements;
    }

    bool attach_cache(const std::filesystem::path& root,const std::string& provenance,
                      const Bf16Gemm& gemm,const std::array<ProjectionSite,Shapes>& sites) {
        if (!flags || root.empty()) return false;
        const auto key=bind_projection_sites(shapes,sites,gemm,provenance);
        if (key.empty()) return false;
        owner=&gemm;
        timings.attach(choices,root,"bf16-short-v6/"+key);
        return timings.restored();
    }

    void begin() {
        choices.begin();
        for (auto& shape:shapes) shape.pending=shape.deferred=0;
    }

    void finish() {
        // Partial residency can expose fewer direct layers than a full
        // comparison needs. Carry timings only after stream completion.
        choices.finish_incremental();
        for (unsigned i=0;i<Shapes;++i) {
            auto& shape=shapes[i];
            if (shape.deferred) {
                shape.seen.set(shape.deferred-short_limit-1);
                shape.deferred=0;
            }
            if (!shape.pending) continue;
            shape.matches[shape.pending]=candidates(shape.m,shape.k,shape.pending) & ~flags[i];
            shape.pending=0;
        }
    }

    // False leaves the output untouched and requests the caller's fallback.
    bool try_product(const Bf16Gemm& gemm,const B* w,const B* x,B* out,
                     unsigned m,unsigned k,unsigned n) {
        if ((owner && owner!=&gemm) || !flags || n<32 || n>limit || !m || !k || m%64 || k%32) return false;
        // Above 512 rows a 32-row tile only saves work in the first
        // half of a 64-row block. Keep full blocks on the vendor path.
        if (n>short_limit && ((n-1)%64>=32 || m%128)) return false;
        const size_t count=size_t(n)*m;
        if (count%256 || 2*count+2>capacity) return false;
        unsigned i=0;
        while (i<Shapes && shapes[i].m && (shapes[i].m!=m || shapes[i].k!=k)) ++i;
        if (i==Shapes) return false;
        auto& shape=shapes[i];
        shape.m=m;
        shape.k=k;
        if (n>short_limit && !shape.seen.test(n-short_limit-1)) {
            shape.deferred=n;
            return false;
        }
        const auto match=shape.matches[n];
        if (match==(1u<<primary)) return false;
        const unsigned active=match ? match : candidates(m,k,n);
        typename Tuning::Options options{};
        for (unsigned v=0;v<options.size();++v) options[v].eligible=active&(1u<<v);
        auto tile=[&](unsigned v,B* dst) {
            if (n>short_limit) TailPanel::product(w,x,dst,m,n,k,0);
            else if (v==standard) short_bf16_product(w,x,dst,m,n,k,k>2ull*m);
            else short_bf16_alternate(w,x,dst,m,n,k);
        };
        if (!match) {
            if (shape.pending || choices.reuse_primary(i,short_timing_bucket(n),options)) return false;
            gemm.product(w,x,out,m,k,n);
            auto other=out+count;
            auto changed=reinterpret_cast<unsigned*>(other+count);
            check(cudaMemsetAsync(changed,0,sizeof(unsigned),cudaStreamPerThread));
            // Reuse one comparison buffer. Each candidate owns one
            // mismatch bit, so a failure cannot disqualify its peer.
            for (unsigned v=1;v<options.size();++v) if (options[v].eligible) {
                tile(v,other);
                compare_projection<<<count/256,256,0,cudaStreamPerThread>>>(out,other,changed,1u<<v);
            }
            check(cudaMemcpyAsync(flags+i,changed,sizeof(unsigned),cudaMemcpyDeviceToHost,cudaStreamPerThread));
            shape.pending=n;
            return true;
        }
        return choices.try_run(i,short_timing_bucket(n),options,0,[&](unsigned v) {
            if (v==primary) gemm.product(w,x,out,m,k,n);
            else tile(v,out);
        },cudaStreamPerThread);
    }
};
} // namespace muxrt::cuda
