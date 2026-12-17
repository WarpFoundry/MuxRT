// Check every active width against the full-reduction worker path.
#include "bf16_fixture.cuh"
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_short_plan.cuh>
#include <cassert>
#include <cstdio>

template<unsigned m,unsigned k,bool Down> void verify() {
    using Gemm=muxrt::cuda::Bf16Gemm;
    constexpr unsigned max_tokens=1024;
    unsigned checks=0;
    auto workspace=alloc<char>(Gemm::workspace_bytes);
    auto w=alloc<B>(m*k),x=alloc<B>(max_tokens*k);
    auto ref=alloc<B>(max_tokens*m),out=alloc<B>((max_tokens+1)*m);
    auto errors=alloc<unsigned>(1);
    {
        Gemm gemm;
        // Row-cache plans use no workspace to keep reductions stable.
        gemm.prepare(m==2560 ? workspace : nullptr,true);
        for(unsigned seed:{71u,1023u,8129721u}) {
            init<<<m*k/256,256>>>(w,seed);
            init<<<max_tokens*k/256,256>>>(x,123456789+seed);
            for(unsigned n=32;n<=max_tokens;++n) {
                if (n>512 && (n-1)%64>=32) continue;
                gemm.product(w,x,ref,m,k,n);
                const bool extra=n<=512 && (n>256 || (n>64 && (n-1)%64<32 && k<=2ull*m));
                for(unsigned alt=0;alt<=unsigned(extra);++alt) {
                    ++checks;
                    check(cudaMemsetAsync(out,0xff,(n+1)*m*sizeof(B)));
                    if (n>512) muxrt::cuda::TailPanel::product(w,x,out,m,n,k,0);
                    else if (!alt) muxrt::cuda::short_bf16_product(w,x,out,m,n,k,Down);
                    else muxrt::cuda::short_bf16_alternate(w,x,out,m,n,k);
                    check(cudaMemsetAsync(errors,0,sizeof(unsigned)));
                    compare<<<m*n/256,256>>>(out,ref,errors);
                    unsigned diff;
                    check(cudaMemcpy(&diff,errors,sizeof(diff),cudaMemcpyDeviceToHost));
                    unsigned short guard[m];
                    check(cudaMemcpy(guard,out+n*m,sizeof(guard),cudaMemcpyDeviceToHost));
                    for(auto word:guard) if(word!=0xffff) throw std::runtime_error("overrun");
                    if(diff) {
                        fprintf(stderr,"seed %u, n=%u, %u differences\n",seed,n,diff);
                        throw std::runtime_error("different BF16 products");
                    }
                }
            }
        }
    }
    for(auto p:{w,x,ref,out}) check(cudaFree(p));
    check(cudaFree(errors));
    check(cudaFree(workspace));
    printf("%u x %u: %u matrices matched bit for bit with intact guard rows\n",m,k,checks);
}

// Two lengths and two reductions sharing the same output dimensions.
// A probe must stay on the reference path until its turn completes.
void verify_plan() {
    using muxrt::cuda::short_timing_bucket;
    for (unsigned rows=32;rows<256;++rows) {
        const bool same=short_timing_bucket(rows)==short_timing_bucket(rows+1);
        assert(same==(rows%8!=0));
    }
    constexpr unsigned m=1024,n=64,k=3072;
    muxrt::cuda::Bf16Gemm gemm;
    gemm.prepare(nullptr,true);
    muxrt::cuda::ShortBf16Plan<2> plan;
    auto w=alloc<B>(m*k),x=alloc<B>(n*k),out=alloc<B>(2*n*m+2);
    init<<<m*k/256,256>>>(w,71);
    init<<<n*k/256,256>>>(x,1023);
    auto run=[&](unsigned columns,unsigned tokens) {
        return plan.try_product(gemm,w,x,out,m,columns,tokens);
    };
    assert(!run(k,n));
    plan.prepare(2*n*m+2);
    plan.begin();
    assert(!run(k,n+1)); // Insufficient comparison workspace.
    assert(run(k,n));
    assert(!run(k,n));
    assert(run(2048,n));
    assert(!run(1024,n)); // Both shape slots are in use.
    check(cudaDeviceSynchronize());
    plan.begin(); // Discard both probes without publishing either.
    assert(run(k,n));
    assert(!run(k,n));
    assert(run(2048,n));
    check(cudaDeviceSynchronize());
    plan.finish();
    plan.begin();
    for (unsigned i=0;i<6;++i) {
        assert(run(k,n));
        assert(run(2048,n));
    }
    assert(run(k,n/2));
    assert(!run(k,n/2));
    check(cudaDeviceSynchronize());
    plan.finish();
    // N-1 shares timing with N. A primary winner can bypass validation.
    // A tile winner must still probe N-1 before serving it from the tile.
    plan.begin();
    const bool probed=run(k,n-1);
    assert(!run(k,n-1));
    check(cudaDeviceSynchronize());
    plan.finish();
    plan.begin();
    assert(run(k,n-1)==probed);
    check(cudaDeviceSynchronize());
    plan.finish();
    // Cross two refresh cycles, checking every probe as well as the
    // cached launches against the same full-reduction cuBLAS product.
    auto ref=alloc<B>(m*n);
    auto errors=alloc<unsigned>(1);
    check(cudaMemsetAsync(errors,0,sizeof(unsigned)));
    for(unsigned turn=0;turn<132;++turn) {
        init<<<n*k/256,256>>>(x,1024+turn);
        gemm.product(w,x,ref,m,k,n);
        plan.begin();
        for(unsigned layer=0;layer<7;++layer) {
            assert(run(k,n));
            compare<<<m*n/256,256>>>(out,ref,errors);
        }
        check(cudaDeviceSynchronize());
        plan.finish();
    }
    unsigned diff;
    check(cudaMemcpy(&diff,errors,sizeof(diff),cudaMemcpyDeviceToHost));
    if(diff) throw std::runtime_error("BF16 refresh changed output");
    check(cudaFree(errors));
    for(auto p:{w,x,out,ref}) check(cudaFree(p));
}

// Restore by declared geometry even when the first layer visited changes.
void verify_restart() {
    using namespace muxrt::cuda;
    constexpr unsigned m=1024,n=64,k=3072;
    char root[]="/tmp/muxrt-short-XXXXXX";
    assert(mkdtemp(root));
    auto w=alloc<B>(m*k),x=alloc<B>(n*k),out=alloc<B>(2*n*m+2),ref=alloc<B>(n*m);
    auto errors=alloc<unsigned>(1);
    auto scratch=alloc<char>(Bf16Gemm::workspace_bytes);
    check(cudaMemset(errors,0,4));
    {
        Bf16Gemm gemm,with_scratch,other_math;
        gemm.prepare(nullptr,true);
        with_scratch.prepare(scratch,true);
        other_math.prepare(scratch,false);
        assert(!gemm.timing_identity().empty());
        assert(with_scratch.timing_identity()!=other_math.timing_identity());
        std::array<ProjectionSite,2> sites{{{m,k,32},{m,2048,16}}};
        for (unsigned pass=0;pass<2;++pass) {
            ShortBf16Plan<2> plan;
            plan.prepare(2*n*m+2);
            assert(plan.attach_cache(root,"device",gemm,sites)==bool(pass));
            init<<<m*k/256,256>>>(w,71+pass);
            init<<<n*k/256,256>>>(x,910+pass);
            for (unsigned turn=0;turn<3;++turn) {
                plan.begin();
                for (unsigned j=0;j<2;++j) {
                    const unsigned columns=sites[j^pass].k;
                    gemm.product(w,x,ref,m,columns,n);
                    for (unsigned layer=0;layer<7;++layer) {
                        bool handled=plan.try_product(gemm,w,x,out,m,columns,n);
                        // First-turn probes are never reused as numerical clearance.
                        if (!turn && layer) assert(!handled);
                        if (!handled) gemm.product(w,x,out,m,columns,n);
                        compare<<<m*n/256,256>>>(out,ref,errors);
                    }
                }
                check(cudaDeviceSynchronize());
                plan.finish();
            }
            assert(!plan.try_product(with_scratch,w,x,out,m,k,n));
        }
        // A single resident layer contributes one launch per shape.
        // Neither five timed visits nor a restart may publish a prefix.
        const std::array<ProjectionSite,1> sparse_site{{{m,k,32}}};
        auto sparse=[&](unsigned visits,bool hit) {
            ShortBf16Plan<1> plan;
            plan.prepare(2*n*m+2);
            assert(plan.attach_cache(root,"sparse",gemm,sparse_site)==hit);
            for (unsigned j=0;j<visits;++j) for (unsigned size:{32u,64u}) {
                plan.begin();
                gemm.product(w,x,ref,m,k,size);
                assert(plan.try_product(gemm,w,x,out,m,k,size));
                compare<<<m*size/256,256>>>(out,ref,errors);
                check(cudaDeviceSynchronize());
                plan.finish();
            }
        };
        sparse(6,false); // validation plus five samples per bucket
        sparse(7,false); // validation plus two candidates times three rounds
        sparse(0,true);
        auto cold=[&](const Bf16Gemm& g) {
            ShortBf16Plan<2> plan;
            plan.prepare(2*n*m+2);
            assert(!plan.attach_cache(root,"device",g,sites));
        };
        cold(with_scratch);
        std::swap(sites[0],sites[1]);
        cold(gemm);
    }
    unsigned diff;
    check(cudaMemcpy(&diff,errors,4,cudaMemcpyDeviceToHost));
    assert(!diff);
    check(cudaFree(scratch));
    check(cudaFree(errors));
    for (auto p:{w,x,out,ref}) check(cudaFree(p));
    std::filesystem::remove_all(root);
    puts("BF16 restart preserved exact outputs and isolated site order and workspace");
}

void verify_tail_policy() {
    using namespace muxrt::cuda;
    static_assert(!short_bf16_fine_tail(4096,256,1024));
    static_assert(!short_bf16_fine_tail(1024,257,1024));
    static_assert(!short_bf16_fine_tail(1024,257,4096));
    for (int edge=256;edge<512;edge+=64) {
        for (int i=1;i<=64;++i) {
            const int n=edge+i;
            assert(short_bf16_fine_tail(4096,n,1024)==(i<=32));
            const int start=8*short_timing_bucket(n)+1;
            assert(short_bf16_square_alternate(4096,n,1024));
            for (int k:{1024,4096}) {
                assert(short_bf16_square_alternate(1024,n,k)==(i>32));
                assert(short_bf16_square_alternate(1024,n,k)==short_bf16_square_alternate(1024,start,k));
            }
            assert(short_bf16_fine_tail(4096,n,1024)==short_bf16_fine_tail(4096,start,1024));
        }
    }
}

void verify_alternates() {
    using namespace muxrt::cuda;
    constexpr unsigned m=1024,k=1024,max_rows=320;
    constexpr unsigned capacity=2*m*max_rows+2;
    auto w=alloc<B>(m*k),x=alloc<B>(max_rows*k);
    auto out=alloc<B>(capacity+256),ref=alloc<B>(max_rows*m);
    auto errors=alloc<unsigned>(1);
    init<<<m*k/256,256>>>(w,42);
    init<<<max_rows*k/256,256>>>(x,912);
    Bf16Gemm gemm;
    gemm.prepare(nullptr,true);
    ShortBf16Plan<1> plan;
    plan.prepare(capacity);
    check(cudaMemset(errors,0,4));
    check(cudaMemset(out+capacity,0xff,512));
    for(unsigned n:{65u,96u,97u,160u,257u,288u,320u}) {
        gemm.product(w,x,ref,m,k,n);
        for(unsigned turn=0;turn<3;++turn) {
            plan.begin();
            for(unsigned layer=0;layer<12;++layer) {
                bool handled=plan.try_product(gemm,w,x,out,m,k,n);
                if(!turn) assert(handled==(layer==0));
                else assert(handled);
                if(!handled) gemm.product(w,x,out,m,k,n);
                compare<<<m*n/256,256>>>(out,ref,errors);
            }
            check(cudaDeviceSynchronize());
            plan.finish();
        }
    }
    unsigned diff;
    check(cudaMemcpy(&diff,errors,4,cudaMemcpyDeviceToHost));
    assert(!diff);
    unsigned short guard[256];
    check(cudaMemcpy(guard,out+capacity,sizeof(guard),cudaMemcpyDeviceToHost));
    for(auto word:guard) assert(word==0xffff);
    // A failed comparison marks only its own bit and preserves earlier failures.
    check(cudaMemset(out,0xff,256*sizeof(B)));
    for(unsigned mask:{2u,4u}) {
        compare_projection<<<1,256>>>(out,ref,errors,mask);
        check(cudaMemcpy(&diff,errors,4,cudaMemcpyDeviceToHost));
        assert(diff==(mask==2 ? 2u : 6u));
    }
    check(cudaFree(errors));
    for(auto p:{w,x,out,ref}) check(cudaFree(p));
    puts("BF16 alternate tiles, independent mismatch flags and output guards passed");
}

void verify_long_tail() {
    using namespace muxrt::cuda;
    constexpr unsigned m=1024,k=2048,n=992;
    Bf16Gemm gemm;
    gemm.prepare(nullptr,true);
    ShortBf16Plan<1> plan;
    auto w=alloc<B>(m*k),x=alloc<B>(n*k),out=alloc<B>(2*n*m+2);
    init<<<m*k/256,256>>>(w,53);
    init<<<n*k/256,256>>>(x,412);
    plan.prepare(2*n*m+2);
    auto run=[&](unsigned rows) { return plan.try_product(gemm,w,x,out,m,k,rows); };
    for (unsigned turn=0;turn<4;++turn) {
        plan.begin();
        for (unsigned layer=0;layer<8;++layer) {
            assert(!run(545) && !run(960) && !run(1025));
            const bool handled=run(n);
            if (turn<2 || (turn==2 && layer)) assert(!handled);
            else if (turn==2) assert(handled);
        }
        check(cudaDeviceSynchronize());
        if (turn) plan.finish(); // Discard the first turn.
    }
    plan.begin();
    assert(!run(n-1)); // Timing alone never qualifies a new length.
    plan.finish();
    for (auto p:{w,x,out}) check(cudaFree(p));
    puts("Long BF16 first use, abort and tail boundaries passed");
}

int main() {
    verify_long_tail();
    verify_tail_policy();
    verify_alternates();
    verify_restart();
    verify_plan();
    // QKV, output, gate/up and down projections for each row-cache plan.
    verify<4096,1024,false>();
    verify<1024,2048,false>();
    verify<6144,1024,false>();
    verify<1024,3072,true>();
    verify<6144,2048,false>();
    verify<2048,2048,false>();
    verify<16384,2048,false>();
    verify<2048,8192,true>();
    verify<2560,9728,true>();
}
