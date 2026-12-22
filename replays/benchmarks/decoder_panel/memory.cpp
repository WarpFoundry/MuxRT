#include <initializer_list>
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

static void check(CUptiResult rc) {
    if (rc!=CUPTI_SUCCESS) {
        fprintf(stderr,"CUPTI memory probe failed (%d)\n",int(rc));
        abort();
    }
}
static void CUPTIAPI request(uint8_t** buffer,size_t* size,size_t* count) {
    *size=1u<<20;
    *count=0;
    *buffer=static_cast<uint8_t*>(malloc(*size));
    if(!*buffer) abort();
}
static void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t* buf,size_t,size_t bytes) {
    CUpti_Activity* activity=nullptr;
    while(bytes) {
        auto rc=cuptiActivityGetNextRecord(buf,bytes,&activity);
        if(rc==CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(rc);
        if(activity->kind!=CUPTI_ACTIVITY_KIND_MEMORY2) continue;
        auto& r=*reinterpret_cast<CUpti_ActivityMemory4*>(activity);
        fprintf(stderr,"allocation %d %u %u %lu %u %u %lu %lu\n",getpid(),r.deviceId,r.contextId,
                r.timestamp,unsigned(r.memoryKind),unsigned(r.memoryOperationType),r.address,r.bytes);
    }
    size_t lost=0;
    check(cuptiActivityGetNumDroppedRecords(ctx,stream,&lost));
    if(lost) abort();
    free(buf);
}
static void finish() {
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    fprintf(stderr,"flushed %d\n",getpid());
}
#include <cupti_driver_cbid.h>
static CUpti_SubscriberHandle sub;
static void CUPTIAPI record(void*,CUpti_CallbackDomain,CUpti_CallbackId id,const void* ptr) {
    auto* d=static_cast<const CUpti_CallbackData*>(ptr);
    if(d->callbackSite!=CUPTI_API_EXIT || *static_cast<CUresult*>(d->functionReturnValue)!=CUDA_SUCCESS) return;
    auto emit=[&](const char* action,uint64_t handle,uint64_t address,uint64_t bytes) {
        fprintf(stderr,"vmm %d %s %lu %lu %lu\n",getpid(),action,handle,address,bytes);
    };
    switch(id) {
    case CUPTI_DRIVER_TRACE_CBID_cuMemCreate: {
        auto& p=*static_cast<const cuMemCreate_params*>(d->functionParams);
        if(p.prop->location.type!=CU_MEM_LOCATION_TYPE_DEVICE || p.prop->location.id!=0) abort();
        emit("create",*p.handle,0,p.size);
        break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemRelease:
        emit("release",static_cast<const cuMemRelease_params*>(d->functionParams)->handle,0,0);
        break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemMap: {
        auto& p=*static_cast<const cuMemMap_params*>(d->functionParams);
        emit("map",p.handle,p.ptr,p.size);
        break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemUnmap: {
        auto& p=*static_cast<const cuMemUnmap_params*>(d->functionParams);
        emit("unmap",0,p.ptr,p.size);
        break;
    }
    }
}
extern "C" int InitializeInjection() {
    check(cuptiSubscribe(&sub,record,nullptr));
    for(auto id:{CUPTI_DRIVER_TRACE_CBID_cuMemCreate,CUPTI_DRIVER_TRACE_CBID_cuMemRelease,
                 CUPTI_DRIVER_TRACE_CBID_cuMemMap,CUPTI_DRIVER_TRACE_CBID_cuMemUnmap})
        check(cuptiEnableCallback(1,sub,CUPTI_CB_DOMAIN_DRIVER_API,id));
    check(cuptiActivityRegisterCallbacks(request,complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMORY2));
    if(atexit(finish)) abort();
    return 1;
}
