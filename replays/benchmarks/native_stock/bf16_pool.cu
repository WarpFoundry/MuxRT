// A real eager projection competes with a persistent allocation in the same grant.
#include "bf16_fixture.cuh"
#include <muxrt/cuda_device_profile.hpp>
#include <muxrt/bf16_views.cuh>
#include <muxrt/cuda_fixed_pool.hpp>
#include <cassert>
#include <cstdio>

int main(int argc,char** argv) {
    assert(argc==2);
    constexpr size_t mib=1u<<20;
    constexpr unsigned m=16384,k=2048,lanes=16,tiles=m*k/256;
    constexpr size_t full=size_t(m)*k*sizeof(B);
    using Plan=muxrt::cuda::Bf16PanelPlan<1>;
    muxrt::CudaFixedPool pool;
    pool.prepare({{"domain",argv[1]},{"peak_mib",1024},{"outside_pool_mib",128}});
    muxrt::cuda::Bf16Gemm gemm;
    gemm.prepare(nullptr,true);
    int cache;
    check(cudaDeviceGetAttribute(&cache,cudaDevAttrL2CacheSize,0));
    const auto panel=Plan::panel_rows(m,k,cache);
    if (!panel || panel*k*sizeof(B)>24*mib) {
        puts("no eligible panel under the test budget");
        return 77;
    }
    auto weights=static_cast<B*>(pool.take(full,"weights"));
    auto packed=static_cast<unsigned*>(pool.take(tiles*129*sizeof(unsigned),"packed"));
    auto flags=static_cast<unsigned*>(pool.take(2*sizeof(unsigned),"flags"));
    auto x=static_cast<B*>(pool.take(1024*k*sizeof(B),"activations"));
    auto out=static_cast<B*>(pool.take(1024*m*sizeof(B),"output"));
    auto ref=static_cast<B*>(pool.take(1024*m*sizeof(B),"reference"));
    init<<<tiles,256>>>(weights,71);
    init<<<1024*k/256,256>>>(x,9213);
    check(cudaMemset(flags,0,8));
    muxrt::cuda::bf16_rows::encode_standalone<lanes><<<tiles/4,128>>>(
        weights,packed,tiles,k,flags,tiles);
    check(cudaStreamSynchronize(cudaStreamPerThread));
    auto base=pool.used_bytes();
    auto pressure=[&] {
        return pool.take(pool.grant_bytes()-base-32*mib,"concurrent request");
    };
    char root[]="/tmp/muxrt-panel-XXXXXX";
    assert(mkdtemp(root));
    const std::array<muxrt::cuda::ProjectionSite,1> sites{{{m,k,lanes}}};
    Plan plan;
    plan.prepare(0,1024*m);
    for (unsigned n:{128u,1024u}) {
        if (n>512 && (m/panel<4 || panel%512)) continue;
        auto project=[&] {
            return plan.try_product_pooled<lanes>(gemm,packed,pool,x,out,m,k,n,full);
        };
        gemm.product(weights,x,ref,m,k,n);
        plan.begin();
        void* live=pressure();
        assert(!project()); // No room to validate a fresh shape.
        pool.release(live);
        assert(project());
        compare<<<n*m/256,256>>>(out,ref,flags+1);
        check(cudaStreamSynchronize(cudaStreamPerThread));
        live=pressure();
        for (unsigned j=0;j<6;++j) {
            check(cudaMemsetAsync(out,0xff,n*m*sizeof(B)));
            assert(project());
            compare<<<n*m/256,256>>>(out,ref,flags+1);
        }
        check(cudaStreamSynchronize(cudaStreamPerThread));
        pool.release(live);
        assert(pool.used_bytes()==base);
        for (unsigned j=0;j<12;++j) {
            assert(project());
            compare<<<n*m/256,256>>>(out,ref,flags+1);
        }
        unsigned diff;
        check(cudaMemcpy(&diff,flags+1,4,cudaMemcpyDeviceToHost));
        plan.finish();
        assert(!diff && pool.used_bytes()==base);
        // A partially resident worker can restore a single matrix per
        // turn. Alternate grants once, then finish a full comparison.
        muxrt_cuda_device_v1 hardware{};
        check(muxrt::cuda::inspect_device(hardware));
        assert(hardware.l2_bytes==size_t(cache));
        // Drop the first worker before it can publish any winner.
        // Then allow three disrupted turns and three samples for
        // each of up to five candidates in the fresh worker.
        for (unsigned turns:{4u,3u+3u*5u}) {
            Plan sparse;
            sparse.prepare(hardware,1024*m);
            const auto hits=sparse.attach_cache(root,"test",gemm,sites);
            assert(!hits.long_rows && hits.short_rows==(n>512));
            for (unsigned turn=0;turn<turns;++turn) {
                sparse.begin();
                live=turn==2 ? pressure() : nullptr;
                check(cudaMemsetAsync(out,0xff,n*m*sizeof(B)));
                assert(sparse.try_product_pooled<lanes>(gemm,packed,pool,x,out,m,k,n,full));
                compare<<<n*m/256,256>>>(out,ref,flags+1);
                check(cudaMemcpy(&diff,flags+1,4,cudaMemcpyDeviceToHost));
                sparse.finish();
                if (live) pool.release(live);
                assert(!diff && pool.used_bytes()==base);
            }
        }
        // Previous timings do not qualify a new instance's numeric result.
        Plan restart;
        restart.prepare(hardware,1024*m);
        auto hits=restart.attach_cache(root,"test",gemm,sites);
        assert(hits.short_rows && hits.long_rows==(n>512));
        restart.begin();
        live=pressure();
        assert(!restart.try_product_pooled<lanes>(gemm,packed,pool,x,out,m,k,n,full));
        pool.release(live);
        assert(!restart.try_product_pooled<32>(gemm,packed,pool,x,out,m,k,n,full));
        assert(restart.try_product_pooled<lanes>(gemm,packed,pool,x,out,m,k,n,full));
        live=pressure();
        assert(restart.try_product_pooled<lanes>(gemm,packed,pool,x,out,m,k,n,full));
        compare<<<n*m/256,256>>>(out,ref,flags+1);
        check(cudaMemcpy(&diff,flags+1,4,cudaMemcpyDeviceToHost));
        restart.finish();
        pool.release(live);
        assert(!diff && pool.used_bytes()==base);
        printf("BF16 width %u: full and constrained pool agree with cuBLAS\n",n);
    }
    // Load-time view placement borrows the same activation arena.
    muxrt_cuda_device_v1 device{};
    check(muxrt::cuda::inspect_device(device));
    auto views=static_cast<B*>(pool.take(full+4,"view grant"));
    auto scratch=static_cast<B*>(pool.take(full,"restore"));
    const B* first=nullptr;
    const B* second=nullptr;
    muxrt::cuda::Bf16Views placement;
    placement.add({m,k,lanes},packed,&first);
    placement.add({m,k,lanes},packed,&second);
    auto run=[&](size_t grant,size_t capacity,const char* identity="release-a") {
        first=second=nullptr;
        return placement.prepare(gemm,device,96,views,grant,scratch,capacity,x,1024*k,out,1024*m,root,identity);
    };
    bool refused=false;
    try { run(m*k,m*k-1); }
    catch (const std::invalid_argument&) { refused=true; }
    assert(refused && !first && !second);
    auto none=run(m*k-1,m*k);
    assert(!first && !second && !none.counts.at(0));
    check(cudaMemset(views+m*k,0xff,4));
    auto chosen=run(m*k,m*k);
    assert(chosen.costs.at(0).copies==2 && chosen.costs.at(0).bytes==full);
    assert(chosen.counts.at(0)==unsigned(chosen.costs[0].saving>0));
    assert(!second && first==(chosen.counts[0] ? views : nullptr));
    unsigned guard,diff;
    check(cudaMemcpy(&guard,views+m*k,4,cudaMemcpyDeviceToHost));
    assert(guard==~0u);
    // Even when the measured saving is negative, the probe had to
    // reconstruct exactly one complete matrix in the grant.
    compare<<<m*k/256,256>>>(views,weights,flags+1);
    check(cudaMemcpy(&diff,flags+1,4,cudaMemcpyDeviceToHost));
    assert(!diff);
    assert(!chosen.restored && !none.restored);
    auto restored=run(m*k,m*k);
    assert(restored.restored && restored.counts==chosen.counts);
    assert(restored.costs[0].saving==chosen.costs[0].saving);
    assert(!second && first==(chosen.counts[0] ? views : nullptr));
    assert(run(m*k-1,m*k).restored);
    assert(!run(m*k,m*k,"release-b").restored);
    assert(!run(m*k,m*k,"").restored);
    refused=false;
    try { run(m*k,m*k-1); }
    catch (const std::invalid_argument&) { refused=true; }
    assert(refused && !first && !second);
    pool.release(scratch);
    pool.release(views);
    assert(pool.used_bytes()==base);
    puts("BF16 measured grant, refusal and exact view checks passed");
    std::filesystem::remove_all(root);
    for (auto p:{weights,x,out,ref}) pool.release(p);
    pool.release(packed);
    pool.release(flags);
}
