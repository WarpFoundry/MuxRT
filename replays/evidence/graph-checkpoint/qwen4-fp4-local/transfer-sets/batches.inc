#include <initializer_list>
#include <mutex>
#include <unordered_map>
// Process-local ordinals only. Never read the buffers or write addresses.
static CUpti_SubscriberHandle subscriber;
static FILE* batches;
static constexpr size_t extent=1769472;
static void transfer(uint64_t time, CUdeviceptr src, CUdeviceptr dst, size_t bytes) {
    if(bytes!=extent) return;
    static std::mutex mutex;
    static std::unordered_map<CUdeviceptr,unsigned> sources,targets;
    std::lock_guard<std::mutex> guard(mutex);
    auto a=sources.emplace(src,sources.size()+1).first->second;
    auto b=targets.emplace(dst,targets.size()+1).first->second;
    if(fprintf(batches,"%llu %u %u\n",(unsigned long long)time,a,b)<0) abort();
}
static void CUPTIAPI track(void*, CUpti_CallbackDomain, CUpti_CallbackId id, const void* data) {
    auto cb=static_cast<const CUpti_CallbackData*>(data);
    if(cb->callbackSite!=CUPTI_API_ENTER) return;
    auto time=timestamp();
    switch(id) {
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyBatchAsync_v2: {
        auto p=static_cast<const cuMemcpyBatchAsync_v2_params*>(cb->functionParams);
        for(size_t i=0;i<p->count;++i) transfer(time,p->srcs[i],p->dsts[i],p->sizes[i]);
        break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2: {
        auto p=static_cast<const cuMemcpyHtoDAsync_v2_params*>(cb->functionParams);
        transfer(time,reinterpret_cast<CUdeviceptr>(p->srcHost),p->dstDevice,p->ByteCount);
        break;
    }
    }
}
static void enable_batches() {
    batches=fopen(getenv("MUXRT_BATCH_FILE"),"wx");
    if(!batches) abort();
    check(cuptiSubscribe(&subscriber,track,nullptr));
    for(auto id : {CUPTI_DRIVER_TRACE_CBID_cuMemcpyBatchAsync_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2})
        check(cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,id));
}
