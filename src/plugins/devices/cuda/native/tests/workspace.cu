// Exercise the real fixed pool, including allocator refusal below the grant.
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/session_cache.hpp>
#include <muxrt/session_slot.hpp>
#include <muxrt/kernel_pair_tuning.cuh>
#include <cassert>

static void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

__global__ void compute(unsigned* output,unsigned* scratch,size_t words,unsigned delay) {
    auto start=clock64();
    while (clock64()-start<delay) {}
    *output=scratch ? scratch[0]+scratch[words-1] : 17;
}

int main(int argc,char** argv) {
    assert(argc==2);
    constexpr size_t mib=1u<<20;
    const muxrt::Json funding={{"domain",argv[1]},{"peak_mib",1024},{"outside_pool_mib",128}};
    const muxrt::Json peak={{argv[1],1024}};
    {
        cudaMemPool_t before{},after{};
        check(cudaDeviceGetMemPool(&before,0));
        muxrt::CudaFixedPool fixed(muxrt::CudaFixedPool::Lifetime::LoadOnly);
        fixed.prepare(funding);
        check(cudaDeviceGetMemPool(&after,0));
        assert(before==after);
        try {
            fixed.ready(peak);
            assert(false);
        } catch(const std::runtime_error&) {}
        auto *block=fixed.take(8*mib,"initial state");
        const auto receipt=fixed.ready(peak);
        assert(receipt.at("sealed")==true && receipt.at("peak_mib")==1024);
        const auto backing=receipt.at("backed_bytes").get<uint64_t>();
        assert(receipt.at("pool_limit_bytes")==backing);
        assert(backing>=fixed.used_bytes() && backing<fixed.grant_bytes());
        try {
            fixed.take(256,"late allocation");
            assert(false);
        } catch(const std::logic_error&) {}
        assert(!fixed.with_workspace(1,0,[](void*){assert(false);}));
        assert(fixed.with_workspace(0,0,[](void* ptr){assert(!ptr);}));
        check(cudaMemset(block,0,8*mib));
        assert(fixed.ready(peak).at("backed_bytes")==backing);
        fixed.release(block);
    }
    using Lifetime=muxrt::CudaFixedPool::Lifetime;
    {
        auto fixed=std::make_shared<muxrt::CudaFixedPool>(Lifetime::Pending);
        fixed->prepare(funding);
        try { fixed->take(mib,"unplanned"); assert(false); } catch (const std::runtime_error&) {}
        try { fixed->ready(peak); assert(false); } catch (const std::logic_error&) {}
        try { fixed->with_workspace(mib,0,[](void*){}); assert(false); } catch (const std::logic_error&) {}
        fixed->select_lifetime(Lifetime::LoadOnly);
        try { fixed->select_lifetime(Lifetime::Dynamic); assert(false); } catch (const std::logic_error&) {}
        {
            auto arena=std::make_shared<muxrt::cuda::SessionCache>(fixed,mib);
            muxrt::SessionSlot session(arena,mib);
            const auto receipt=fixed->ready(peak);
            assert(receipt.at("sealed")==true);
            for (int i=0;i<3;++i) {
                auto* block=session.take(mib,"session");
                check(cudaMemsetAsync(block,i,mib,cudaStreamPerThread));
                check(cudaStreamSynchronize(cudaStreamPerThread));
                session.release(block);
                assert(fixed->ready(peak).at("used_bytes")==receipt.at("used_bytes"));
            }
        }
        assert(!fixed->used_bytes());
    }
    auto backing=std::make_shared<muxrt::CudaFixedPool>(Lifetime::Pending);
    auto& pool=*backing;
    pool.prepare(funding);
    pool.select_lifetime(Lifetime::Dynamic);
    const auto receipt=pool.ready(peak);
    assert(receipt.at("sealed")==false && receipt.at("backed_bytes")>=pool.grant_bytes());
    int capacity,maximum;
    check(cudaDeviceGetAttribute(&capacity,cudaDevAttrMaxPersistingL2CacheSize,0));
    check(cudaDeviceGetAttribute(&maximum,cudaDevAttrMaxAccessPolicyWindowSize,0));
    if (capacity>0 && maximum>0) {
        auto hint=[] {
            cudaStreamAttrValue attr{};
            check(cudaStreamGetAttribute(cudaStreamPerThread,cudaStreamAttributeAccessPolicyWindow,&attr));
            return attr.accessPolicyWindow;
        };
        size_t initial,restored;
        check(cudaDeviceGetLimit(&initial,cudaLimitPersistingL2CacheSize));
        size_t fit=std::min(capacity,maximum);
        for (auto size:{fit,fit+256}) {
            if (size>pool.grant_bytes()) continue;
            muxrt::cuda::SessionCache arena(backing,size);
            for (int i=0;i<2;++i) {
                auto block=arena.take(size,"session");
                auto policy=hint();
                if (size==fit) {
                    assert(policy.base_ptr==block && policy.num_bytes==size);
                    assert(policy.hitProp==cudaAccessPropertyPersisting);
                } else assert(policy.num_bytes==0);
                assert(arena.used_bytes()==pool.used_bytes());
                arena.release(block);
                assert(!hint().num_bytes && !arena.used_bytes());
            }
        }
        check(cudaDeviceGetLimit(&restored,cudaLimitPersistingL2CacheSize));
        assert(restored==initial);
    }
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto* output=static_cast<unsigned*>(pool.take(256,"output"));
    const auto base=pool.used_bytes();
    using Plan=muxrt::cuda::KernelTuning<2,1,3>;
    Plan plan;
    Plan::Options options{{{0},{4*mib},{64*mib}}};
    auto run=[&](unsigned expected,size_t ceiling) {
        unsigned calls=0;
        bool ran=plan.try_run_pooled(0,0,options,ceiling,pool,stream,[&](unsigned v,void* ptr) {
            ++calls;
            assert(v==expected && !pool.owns(ptr));
            auto* scratch=static_cast<unsigned*>(ptr);
            size_t words=options[v].workspace_bytes/sizeof(unsigned);
            assert(bool(ptr)==bool(words));
            if (ptr) {
                check(cudaMemsetAsync(scratch,0,sizeof(unsigned),stream));
                check(cudaMemsetAsync(scratch+words-1,0,sizeof(unsigned),stream));
                check(cudaMemsetAsync(scratch,17,1,stream));
            }
            compute<<<1,1,0,stream>>>(output,scratch,words,(2-v)*2000000);
            check(cudaGetLastError());
        });
        assert(ran && calls==1);
    };
    auto finish=[&] {
        check(cudaStreamSynchronize(stream));
        plan.finish();
        unsigned value=0;
        check(cudaMemcpy(&value,output,sizeof(value),cudaMemcpyDeviceToHost));
        assert(value==17);
    };
    auto grant=pool.grant_bytes();
    plan.begin();
    for (unsigned j=0;j<9;++j) run(j%3,grant);
    finish();
    assert(pool.used_bytes()==base && plan.select(0,0,options,grant)==2);

    void* pressure=pool.take(grant-32*mib,"other live allocations");
    plan.begin();
    run(1,grant);
    auto large_only=options;
    large_only[0].eligible=large_only[1].eligible=false;
    assert(!plan.try_run_pooled(0,0,large_only,grant,pool,stream,[](unsigned,void*){assert(false);}));
    finish();
    pool.release(pressure);
    plan.begin();
    run(0,0);
    run(2,grant);
    finish();

    struct Failed {};
    unsigned calls=0;
    plan.begin();
    try {
        plan.try_run_pooled(0,0,options,grant,pool,stream,[&](unsigned,void* ptr){
            ++calls;
            check(cudaMemsetAsync(ptr,0,256,stream));
            throw Failed{};
        });
        assert(false);
    } catch (Failed&) {}
    check(cudaStreamSynchronize(stream));
    assert(calls==1 && pool.used_bytes()==base);

    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    try {
        pool.with_workspace(mib,stream,[](void*){assert(false);});
        assert(false);
    } catch (const std::logic_error&) {}
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream,&graph));
    if (graph) check(cudaGraphDestroy(graph));
    assert(pool.high_water_bytes()<=grant);
    pool.release(output);
    check(cudaStreamDestroy(stream));
}
