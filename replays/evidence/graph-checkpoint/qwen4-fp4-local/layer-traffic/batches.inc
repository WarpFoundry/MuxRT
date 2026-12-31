#include <initializer_list>
// Only aggregate transfer sizes and the monotonic submission time.
static CUpti_SubscriberHandle subscriber;
static FILE* batches;
static void CUPTIAPI count_batch(void*, CUpti_CallbackDomain, CUpti_CallbackId id, const void* data) {
    auto cb=static_cast<const CUpti_CallbackData*>(data);
    if(cb->callbackSite!=CUPTI_API_ENTER) return;
    const auto time=timestamp();
    size_t bytes=0, count=0;
    switch(id) {
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyBatchAsync_v2: {
        auto p=static_cast<const cuMemcpyBatchAsync_v2_params*>(cb->functionParams);
        count=p->count;
        for(size_t i=0;i<count;++i) bytes+=p->sizes[i];
        break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2:
        bytes=static_cast<const cuMemcpyHtoDAsync_v2_params*>(cb->functionParams)->ByteCount;
        count=1;
        break;
    default: return;
    }
    if(bytes>=1769472 && fprintf(batches,"%llu %zu %zu\n",(unsigned long long)time,count,bytes)<0) abort();
}
static void enable_batches() {
    batches=fopen(getenv("MUXRT_BATCH_FILE"),"wx");
    if(!batches) abort();
    check(cuptiSubscribe(&subscriber,count_batch,nullptr));
    for(auto id : {CUPTI_DRIVER_TRACE_CBID_cuMemcpyBatchAsync_v2,CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2})
        check(cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,id));
}
